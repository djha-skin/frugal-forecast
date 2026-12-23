#!/usr/bin/env python3
"""Resumable, single-core experimental learner for historical sunspot forecasts."""
import argparse, json, time, sys, os, signal, resource, fcntl
from pathlib import Path
import benchmark as b
import numpy as np

VERSION=1
STOP=False
def stop(*_):
    global STOP
    STOP=True

def save(path, meta, p, m, v, best):
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        arrays={f"{name}{i}":a for name,arr in (("p",p),("m",m),("v",v),("best",best)) for i,a in enumerate(arr)}
        np.savez_compressed(f,meta=json.dumps(meta),**arrays)
        f.flush();os.fsync(f.fileno())
    tmp.replace(path)

def status(path, meta):
    data={k:meta[k] for k in ("seed","width","epoch","steps","last_dev_rmse","best_dev_rmse","best_epoch","train_seconds","history","data_sha256")}
    data["peak_rss_mib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n");tmp.replace(path)

def initial(seed,width,digest,horizon):
    rng=np.random.default_rng(seed)
    p=[rng.normal(0,.15,(1,width)),rng.normal(0,.1,(width,width)),
       np.zeros(width),rng.normal(0,.1,(width,1)),np.zeros(1)]
    meta=dict(version=VERSION,seed=seed,width=width,horizon=horizon,data_sha256=digest,
              epoch=0,steps=0,best_dev_rmse=None,best_epoch=0,last_dev_rmse=None,
              train_seconds=0.,history=[],rng=rng.bit_generator.state)
    return meta,p,[np.zeros_like(a) for a in p],[np.zeros_like(a) for a in p],[a.copy() for a in p],rng

def restore(path,seed,width,digest,horizon):
    with np.load(path,allow_pickle=False) as f:
        meta=json.loads(str(f["meta"]))
        if (meta["version"],meta["seed"],meta["width"],meta["data_sha256"],meta["horizon"])!=(VERSION,seed,width,digest,horizon):
            raise ValueError("Incompatible checkpoint; use a new run directory")
        groups=[[f[f"{name}{i}"].copy() for i in range(5)] for name in ("p","m","v","best")]
    rng=np.random.default_rng();rng.bit_generator.state=meta["rng"]
    return meta,*groups,rng

def forward(x,p):
    wx,wh,bias,wy,by=p
    hs=[np.zeros((len(x),len(bias)))]
    for t in range(x.shape[1]):
        hs.append(np.tanh(x[:,t,None]*wx+hs[-1]@wh+bias))
    return (hs[-1]@wy+by).ravel(),hs

def epoch(x,labels,indices,p,m,v,rng,steps):
    for ids in np.array_split(rng.permutation(indices),max(1,int(np.ceil(len(indices)/64)))):
        pred,hs=forward(x[ids],p)
        delta=(2/len(ids))*(pred-labels[ids])[:,None]
        grad=[np.zeros_like(a) for a in p]
        grad[3]=hs[-1].T@delta;grad[4]=delta.sum(axis=0)
        dh=delta@p[3].T
        for j in range(x.shape[1]-1,-1,-1):
            dz=dh*(1-hs[j+1]**2)
            grad[0]+=x[ids,j,None].T@dz;grad[1]+=hs[j].T@dz;grad[2]+=dz.sum(axis=0)
            dh=dz@p[1].T
        norm=np.sqrt(sum(np.sum(g*g) for g in grad));steps+=1
        for i,g in enumerate(grad):
            g=g*min(1,5/max(norm,1e-12))
            m[i]=.9*m[i]+.1*g;v[i]=.999*v[i]+.001*g*g
            p[i]-=.003*(m[i]/(1-.9**steps))/(np.sqrt(v[i]/(1-.999**steps))+1e-8)
    return steps

def train(args):
    global STOP
    STOP=False
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    args.run.mkdir(parents=True,exist_ok=True)
    with (args.run/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=args.run/"checkpoint.npz";report=args.run/"progress.json"
        y,z,x,origin,target,masks,mu,sd,digest=b.problem(args.horizon)
        tr,dev,_=masks;labels=z[target]
        # Long-running training NEVER evaluates the previously exposed test.
        state=restore(path,args.seed,args.width,digest,args.horizon) if path.exists() else initial(args.seed,args.width,digest,args.horizon)
        meta,p,m,v,best,rng=state
        start=time.monotonic();previous=meta["train_seconds"];end=meta["epoch"]+args.epochs
        while meta["epoch"]<end and not STOP and time.monotonic()-start<args.seconds:
            meta["steps"]=epoch(x,labels,np.flatnonzero(tr),p,m,v,rng,meta["steps"])
            meta["epoch"]+=1
            pred,_=forward(x[dev],p);score=b.rmse(y[target[dev]],np.maximum(pred*sd+mu,0))
            if not np.isfinite(score):raise FloatingPointError("Nonfinite development score; last checkpoint retained")
            meta["last_dev_rmse"]=score
            improved=meta["best_dev_rmse"] is None or score<meta["best_dev_rmse"]
            if improved:
                meta["best_dev_rmse"]=score;meta["best_epoch"]=meta["epoch"]
                best=[a.copy() for a in p]
            if improved or meta["epoch"]%25==0:
                meta["history"].append({"epoch":meta["epoch"],"dev_rmse":score,"best_dev_rmse":meta["best_dev_rmse"],"elapsed_s":previous+time.monotonic()-start})
                print(f'epoch {meta["epoch"]}: dev RMSE={score:.6f}; best={meta["best_dev_rmse"]:.6f} at {meta["best_epoch"]}',flush=True)
            if improved or meta["epoch"]%25==0:
                meta["rng"]=rng.bit_generator.state;meta["train_seconds"]=previous+time.monotonic()-start
                save(path,meta,p,m,v,best);status(report,meta)
            if args.patience and meta["epoch"]-meta["best_epoch"]>=args.patience:
                print("Plateau: stopping this trial; resume or start another seed/width.",flush=True);break
        meta["rng"]=rng.bit_generator.state;meta["train_seconds"]=previous+time.monotonic()-start
        save(path,meta,p,m,v,best);status(report,meta)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--seed",type=int,default=7);p.add_argument("--width",type=int,default=16,choices=(8,16,32,64))
    p.add_argument("--horizon",type=int,default=12,choices=(1,12))
    p.add_argument("--epochs",type=int,default=1000,help="additional epochs (resume from checkpoint)")
    p.add_argument("--seconds",type=float,default=3600,help="wall-clock training budget")
    p.add_argument("--patience",type=int,default=250,help="stop after this many epochs without a dev improvement; 0 disables")
    a=p.parse_args()
    if a.epochs<=0 or a.seconds<=0 or a.patience<0:p.error("invalid time/epoch budget")
    train(a)
if __name__=="__main__":main()
