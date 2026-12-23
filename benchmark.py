#!/usr/bin/env python3
"""Small CPU-only research benchmark for historical solar activity prediction."""
import argparse, csv, hashlib, json, os, platform, resource, subprocess, sys, time
from pathlib import Path
# Set before importing NumPy, and make thread count reproducible.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = os.environ.get("FRUGAL_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parent
WINDOW = 24
METHODS = ("persistence", "seasonal", "ridge", "reservoir", "rnn")

def load():
    path = ROOT / "data/sunspots.csv"
    rows = list(csv.reader(path.read_text().splitlines(), delimiter=";"))
    records = [(int(r[0]), int(r[1]), float(r[3])) for r in rows
               if r and int(r[0]) <= 2023]
    dates = np.array([y*12+m-1 for y,m,v in records])
    y = np.array([v for _,_,v in records], dtype=np.float64)
    assert len(y) == 3300 and np.all(np.diff(dates)==1) and np.all(y>=0)
    return y, dates, hashlib.sha256(path.read_bytes()).hexdigest()

def problem(horizon):
    y, dates, digest = load()
    # Origins have observations up to and including origin, never after.
    origin = np.arange(131, len(y)-horizon)
    target = origin + horizon
    tdates = dates[target]
    mask = (tdates < 2000*12, (tdates >= 2000*12)&(tdates < 2014*12),
            tdates >= 2014*12)
    # Scaling uses only pre-2000 observations.
    pre = y[dates < 2000*12]
    mu, sd = float(pre.mean()), float(pre.std())
    z = (y-mu)/sd
    x = np.lib.stride_tricks.sliding_window_view(z, WINDOW)[origin-WINDOW+1].copy()
    return y, z, x, origin, target, mask, mu, sd, digest

def rmse(a,b):
    return float(np.sqrt(np.mean((a-b)**2)))

def regression(x,y,alpha):
    x = np.c_[np.ones(len(x)), x]
    reg = np.eye(x.shape[1])*alpha
    reg[0,0] = 0
    return np.linalg.solve(x.T@x+reg,x.T@y)

def apply_reg(x,w):
    return np.c_[np.ones(len(x)), x]@w

def reservoir_features(x, width, seed):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(width,width))/np.sqrt(width)
    w *= rng.random(w.shape)<.15
    w *= .85 / max(np.abs(np.linalg.eigvals(w)).max(), .01)
    u = rng.uniform(-.5,.5,width)
    b = rng.uniform(-.1,.1,width)
    # All origins use the same 24-month input window.
    h = np.zeros((len(x),width))
    for t in range(x.shape[1]):
        h = .7*h + .3*np.tanh(h@w + x[:,t,None]*u+b)
    return np.c_[x[:,-1],h], width*width+2*width

def rnn_epochs(x, y, train, valid, seed, epochs):
    width=16
    rng=np.random.default_rng(seed)
    p=[rng.normal(0,.15,(1,width)),rng.normal(0,.1,(width,width)),
       np.zeros(width),rng.normal(0,.1,(width,1)),np.zeros(1)]
    m=[np.zeros_like(a) for a in p]; v=[np.zeros_like(a) for a in p]
    steps=0
    def forward(batch, params):
        wx,wh,b,wy,by=params
        hs=[np.zeros((len(batch),width))]
        for t in range(batch.shape[1]):
            hs.append(np.tanh(batch[:,t,None]*wx + hs[-1]@wh+b))
        return (hs[-1]@wy+by).ravel(),hs
    best=None; trace=[]; start=time.perf_counter()
    indices=np.flatnonzero(train)
    for epoch in range(1,epochs+1):
        for ids in np.array_split(rng.permutation(indices), max(1,int(np.ceil(len(indices)/64)))):
            pred,hs=forward(x[ids],p)
            delta=(2/len(ids))*(pred-y[ids])[:,None]
            grad=[np.zeros_like(a) for a in p]
            grad[3]=hs[-1].T@delta; grad[4]=delta.sum(axis=0)
            dh=delta@p[3].T
            for j in range(x.shape[1]-1,-1,-1):
                dz=dh*(1-hs[j+1]**2)
                grad[0]+=x[ids,j,None].T@dz
                grad[1]+=hs[j].T@dz
                grad[2]+=dz.sum(axis=0)
                dh=dz@p[1].T
            norm=np.sqrt(sum(np.sum(g*g) for g in grad))
            steps+=1
            for i,g in enumerate(grad):
                g=g*min(1,5/max(norm,1e-12))
                m[i]=.9*m[i]+.1*g; v[i]=.999*v[i]+.001*g*g
                p[i]-=.003*(m[i]/(1-.9**steps))/(np.sqrt(v[i]/(1-.999**steps))+1e-8)
        pred,_=forward(x[valid],p)
        score=rmse(y[valid],pred)
        if epoch==1 or epoch in (2,5,10,20,40,80,160) or epoch==epochs:
            trace.append({"epoch":epoch,"validation_rmse_normalized":score,
                          "elapsed_s":time.perf_counter()-start})
        if best is None or score<best[0]:
            best=(score,epoch,[a.copy() for a in p])
    return forward(x,best[2])[0], sum(a.size for a in p), best[1], trace

def run(method,horizon,epochs,seed):
    y,z,x,origin,target,masks,mu,sd,digest=problem(horizon)
    train,valid,test=masks; labels=z[target]; curve=[]
    start=time.perf_counter(); cpu=time.process_time()
    if method=="persistence":
        pred=z[origin]; params=0; cfg={}
    elif method=="seasonal":
        pred=z[target-132]; params=0; cfg={"lag_months":132}
    elif method in ("ridge","reservoir"):
        f=x; fixed=0
        if method=="reservoir":
            f,fixed=reservoir_features(x,64,seed)
        choices=[]
        for alpha in (.01,.1,1.,10.,100.):
            w=regression(f[train],labels[train],alpha)
            pred=apply_reg(f,w)
            choices.append((rmse(labels[valid],pred[valid]),alpha,pred))
        _,alpha,pred=min(choices,key=lambda q:q[0])
        params=f.shape[1]+1
        cfg={"alpha":alpha,"fixed_weights":fixed}
    else:
        pred,params,epoch,curve=rnn_epochs(x,labels,train,valid,seed,epochs)
        cfg={"selected_epoch":epoch,"epoch_budget":epochs}
    pred=np.maximum(pred*sd+mu,0)
    actual=y[target]
    result=dict(method=method,horizon_months=horizon,seed=seed,trainable_parameters=params,
                configuration=cfg,validation_rmse=rmse(actual[valid],pred[valid]),
                test_rmse=rmse(actual[test],pred[test]),
                test_mae=float(np.mean(np.abs(actual[test]-pred[test]))),
                train_samples=int(train.sum()),validation_samples=int(valid.sum()),
                test_samples=int(test.sum()),elapsed_s=time.perf_counter()-start,
                cpu_s=time.process_time()-cpu,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                data_sha256=digest,curve=curve)
    assert all(np.isfinite(result[k]) for k in ("test_rmse","test_mae","validation_rmse"))
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--method",choices=METHODS);p.add_argument("--horizon",type=int,choices=(1,12),default=1)
    p.add_argument("--epochs",type=int,default=20);p.add_argument("--seed",type=int,default=7)
    p.add_argument("--output",type=Path,default=ROOT/"results"/"pilot.json")
    a=p.parse_args()
    if a.epochs<1 or a.epochs>500: p.error("epochs must be 1..500")
    if a.method:
        print(json.dumps(run(a.method,a.horizon,a.epochs,a.seed)));return
    # Isolate processes so peak RSS is a per-method metric.
    results=[]
    for h in (1,12):
        for method in METHODS:
            raw=subprocess.check_output([sys.executable,__file__,"--method",method,
                  "--horizon",str(h),"--epochs",str(a.epochs),"--seed",str(a.seed)],text=True)
            row=json.loads(raw);results.append(row)
            print(f'{method:12} h={h:2}  RMSE={row["test_rmse"]:7.2f}  {row["elapsed_s"]:7.2f}s  {row["peak_rss_mib"]:6.1f} MiB',flush=True)
            payload={"host":platform.node(),"machine":platform.machine(),"numpy":np.__version__,
                     "threads":int(os.environ["OPENBLAS_NUM_THREADS"]),"results":results}
            tmp=a.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload,indent=2)+"\n");tmp.replace(a.output)

if __name__=="__main__":main()
