#!/usr/bin/env python3
"""Bounded Lamarckian evolution experiment for monthly sunspot forecasts."""
import argparse, fcntl, json, os, resource, signal, time
from pathlib import Path
import benchmark as b
from ratchet import forward
import numpy as np

STOP = False
VERSION = 1

def stop(*_):
    global STOP
    STOP = True

def new_model(rng, width=4):
    p = [rng.normal(0,.15,(1,width)), rng.normal(0,.1,(width,width)),
         np.zeros(width), rng.normal(0,.1,(width,1)), np.zeros(1)]
    mask = rng.random((width,width)) < .4
    # Retain at least one recurrent self-loop.
    mask[0,0] = True
    p[1] *= mask
    return p, mask

def copy_model(model):
    p, mask = model
    return [a.copy() for a in p], mask.copy()

def mutate(model, rng, maximum):
    p, mask = copy_model(model)
    n = len(p[2])
    moves = ['weights', 'edge']
    if n < maximum: moves.append('add_node')
    if n > 2: moves.append('remove_node')
    move = rng.choice(moves)
    if move == 'edge':
        i,j = rng.integers(n,size=2)
        mask[i,j] = not mask[i,j]
        p[1][i,j] = rng.normal(0,.1) if mask[i,j] else 0
    elif move == 'add_node':
        # Keep existing weights and initially make the new neuron's output small.
        p[0] = np.c_[p[0],rng.normal(0,.15,(1,1))]
        p[1] = np.pad(p[1],((0,1),(0,1)))
        mask = np.pad(mask,((0,1),(0,1)))
        i,j = rng.integers(n,size=2)
        mask[i,n] = mask[n,j] = True
        p[1][i,n],p[1][n,j] = rng.normal(0,.1,2)
        p[2] = np.r_[p[2],0.]
        p[3] = np.r_[p[3],rng.normal(0,.02,(1,1))]
    elif move == 'remove_node':
        keep = np.arange(n) != rng.integers(n)
        p = [p[0][:,keep],p[1][np.ix_(keep,keep)],p[2][keep],p[3][keep],p[4]]
        mask = mask[np.ix_(keep,keep)]
    # Inherited weights are mutated, including for structural mutants.
    for a in p:
        a += rng.normal(0,.025,a.shape) * (rng.random(a.shape)<.25)
    p[1] *= mask
    return (p,mask),str(move)

def gradients(x, y, model):
    p,mask = model
    pred,hs = forward(x,p)
    delta = (2/len(x))*(pred-y)[:,None]
    grad = [np.zeros_like(a) for a in p]
    grad[3] = hs[-1].T@delta
    grad[4] = delta.sum(axis=0)
    dh = delta@p[3].T
    for t in range(x.shape[1]-1,-1,-1):
        dz = dh*(1-hs[t+1]**2)
        grad[0] += x[:,t,None].T@dz
        grad[1] += hs[t].T@dz
        grad[2] += dz.sum(axis=0)
        dh = dz@p[1].T
    grad[1] *= mask
    return grad

def learn(model, data, rng, max_epochs, patience):
    x, labels, tr, dev, actual, mu, sd = data
    p,mask = model
    m = [np.zeros_like(a) for a in p]
    v = [np.zeros_like(a) for a in p]
    steps = 0
    best_loss = float('inf')
    stale = 0
    # Convergence proxy: plateau in training loss, not the validation score.
    for ep in range(1,max_epochs+1):
        for ids in np.array_split(rng.permutation(tr),max(1,int(np.ceil(len(tr)/64)))):
            grad = gradients(x[ids],labels[ids],model)
            norm = np.sqrt(sum(np.sum(g*g) for g in grad))
            steps += 1
            for i,g in enumerate(grad):
                g *= min(1,5/max(norm,1e-12))
                m[i] = .9*m[i]+.1*g
                v[i] = .999*v[i]+.001*g*g
                p[i] -= .003*m[i]/(1-.9**steps)/(np.sqrt(v[i]/(1-.999**steps))+1e-8)
            p[1] *= mask
        pred,_ = forward(x[tr],p)
        loss = b.rmse(labels[tr],pred)
        if not np.isfinite(loss): raise FloatingPointError('nonfinite training loss')
        if loss < best_loss*.999:
            best_loss,stale = loss,0
        else:
            stale += 1
        if ep>=min(15,max_epochs) and stale>=patience: break
        if STOP: return None
    pred,_ = forward(x[dev],p)
    score = b.rmse(actual[dev],np.maximum(pred*sd+mu,0))
    if not np.isfinite(score): raise FloatingPointError('nonfinite development score')
    return score, ep, float(loss)

def packed(model,score,epochs,loss,move):
    p,mask=model
    return dict(weights=[a.tolist() for a in p],mask=mask.tolist(),
                score=score,epochs=epochs,training_rmse=loss,mutation=move)

def unpack(item):
    return [np.array(a,dtype=float) for a in item['weights']],np.array(item['mask'],dtype=bool)

def complexity(item):
    n=len(item['mask'])
    return n,int(np.sum(item['mask']))

def rank(item):
    n,edges=complexity(item)
    return item['score'],edges+3*n+1

def atomic(path,value):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(value,f,allow_nan=False,indent=2);f.write('\n')
        f.flush();os.fsync(f.fileno())
    tmp.replace(path)

def summary(state):
    champion=min(state['population'],key=rank)
    n,edges=complexity(champion)
    return dict(generation=state['generation'],best_dev_rmse=champion['score'],
                champion_nodes=n,champion_recurrent_edges=edges,
                champion_parameters=edges+3*n+1,
                total_epochs=state['total_epochs'],evaluated=state['evaluated'],
                train_seconds=state['train_seconds'],history=state['history'],
                data_sha256=state['config']['digest'],
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)

def run(args):
    global STOP
    STOP=False
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    args.run.mkdir(parents=True,exist_ok=True)
    with (args.run/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        y,z,x,origin,target,masks,mu,sd,digest=b.problem(12)
        tr,dev,_=masks
        data=(x,z[target],np.flatnonzero(tr),np.flatnonzero(dev),y[target],mu,sd)
        config=dict(version=VERSION,digest=digest,seed=args.seed,
                    population=args.population,max_width=args.max_width,
                    epochs=args.epochs,patience=args.patience)
        path=args.run/'checkpoint.json'
        rng=np.random.default_rng(args.seed)
        if path.exists():
            state=json.loads(path.read_text())
            if state['config']!=config: raise ValueError('incompatible checkpoint')
            rng.bit_generator.state=state['rng']
        else:
            state=dict(config=config,generation=0,population=[],total_epochs=0,evaluated=0,
                       train_seconds=0.,history=[])
        start=time.monotonic()
        previous=state['train_seconds']
        end=state['generation']+args.generations
        while state['generation']<end and not STOP and time.monotonic()-start<args.seconds:
            old=state['population']
            children=[]
            for _ in range(args.population):
                if STOP: break
                if old:
                    # Tournament selection; elite and all surviving learned weights retained.
                    choices=rng.integers(len(old),size=2)
                    parent=min((old[i] for i in choices),key=rank)
                    model,move=mutate(unpack(parent),rng,args.max_width)
                else:
                    model,move=new_model(rng,min(4,args.max_width)),'initial'
                result=learn(model,data,rng,args.epochs,args.patience)
                if result is None: break
                score,epochs,loss=result
                children.append(packed(model,score,epochs,loss,move))
            if len(children)!=args.population: break
            # Full-generation checkpoint; interrupted partial generation is replayed.
            state['population']=sorted(old+children,key=rank)[:args.population]
            state['generation']+=1
            state['total_epochs']+=sum(c['epochs'] for c in children)
            state['evaluated']+=len(children)
            state['train_seconds']=previous+time.monotonic()-start
            state['rng']=rng.bit_generator.state
            best=state['population'][0]
            nodes,edges=complexity(best)
            state['history'].append(dict(generation=state['generation'],
                best_dev_rmse=best['score'],median_child_rmse=float(np.median([c['score'] for c in children])),
                nodes=nodes,recurrent_edges=edges,
                mutations=[c['mutation'] for c in children],
                population_sizes=[complexity(c) for c in state['population']],
                train_seconds=state['train_seconds'],total_epochs=state['total_epochs']))
            atomic(path,state);atomic(args.run/'progress.json',summary(state))
            print(f"generation {state['generation']}: RMSE {best['score']:.6f}; {nodes} nodes, {edges} recurrent edges; {state['total_epochs']} epochs",flush=True)
        if state['population']:
            atomic(args.run/'progress.json',summary(state))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--population',type=int,default=4,choices=range(2,9))
    p.add_argument('--max-width',type=int,default=16,choices=range(4,17))
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--patience',type=int,default=15)
    p.add_argument('--generations',type=int,default=100)
    p.add_argument('--seconds',type=float,default=3600)
    args=p.parse_args()
    if min(args.epochs,args.patience,args.generations,args.seconds)<=0: p.error('budgets must be positive')
    run(args)
if __name__=='__main__': main()
