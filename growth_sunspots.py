#!/usr/bin/env python3
"""Plateau-sensitive architecture growth for the two historical sunspot benchmarks."""
import argparse, csv, hashlib, json, fcntl, signal, time, resource
from pathlib import Path
import benchmark as b
import evolve_sunspots as e
import numpy as np

VERSION = 1

def monthly_data():
    y,z,x,_,target,masks,mu,sd,digest=b.problem(12)
    tr,dev,_=masks
    return (x,z[target],np.flatnonzero(tr),np.flatnonzero(dev),y[target],mu,sd),digest

def weekly_data(path):
    """Weekly origins, 24 past nonoverlapping 30-day means, +365d trailing mean target."""
    raw=path.read_bytes()
    rows=list(csv.reader(raw.decode().splitlines(),delimiter=';'))
    # No post-development values are used in the experiment.
    records=[(np.datetime64('-'.join(r[:3]),'D'),float(r[4])) for r in rows if int(r[0])<2014]
    dates=np.array([d for d,v in records]); y=np.array([v for d,v in records])
    if not np.all(np.diff(dates)==np.timedelta64(1,'D')):
        raise ValueError('daily source is not contiguous')
    valid=y>=0
    totals=np.r_[0.,np.cumsum(np.where(valid,y,0.))]
    counts=np.r_[0,np.cumsum(valid)]
    def mean_at(ends):
        n=counts[ends+1]-counts[ends+1-30]
        sums=totals[ends+1]-totals[ends+1-30]
        return np.divide(sums,n,out=np.full(sums.shape,np.nan),where=n>=25)
    origins=np.arange(719,len(y)-365,7)
    target=origins+365
    x=mean_at(origins[:,None]-30*np.arange(23,-1,-1))
    actual=mean_at(target)
    keep=np.isfinite(x).all(axis=1)&np.isfinite(actual)
    x,actual,origins,target=x[keep],actual[keep],origins[keep],target[keep]
    tr=np.flatnonzero(dates[target]<np.datetime64('2000-01-01'))
    dev=np.flatnonzero(dates[target]>=np.datetime64('2000-01-01'))
    # Pre-2000 scaling only. Reserve all post-2013 observations from this experiment.
    mu,sd=float(x[tr].mean()),float(x[tr].std())
    data=((x-mu)/sd,(actual-mu)/sd,tr,dev,actual,mu,sd)
    return data,hashlib.sha256(raw).hexdigest(),origins,target,dates

def params(item):
    n,edges=e.complexity(item)
    return edges+3*n+1

def pressure(best,ewma,stale,patience):
    """Small relative gap between EWMA and best indicates a plateau."""
    gap=max(0.,(ewma-best)/max(best,1e-12))
    if gap>=.001 or stale<patience: return 0.
    # Ramp up after the plateau and cap the bonus at 20% of the best raw RMSE.
    return .20*best*min(1.,(stale-patience+1)/patience)

def adjusted(item,bonus,max_width):
    cap=max_width*max_width+3*max_width+1
    return item['score']-bonus*np.log1p(params(item))/np.log1p(cap)

def topology_key(item):
    mask=np.asarray(item['mask'],dtype=bool)
    return (mask.shape,mask.tobytes())

def survivors(candidates,champion,bonus,max_width,population):
    # Always retain the unpenalized champion, irrespective of the growth incentive.
    ordered=sorted(candidates,key=lambda c:(adjusted(c,bonus,max_width),e.rank(c)))
    chosen=[champion]; used={topology_key(champion)}
    # Don't let all exploration slots become copies of the same wiring.
    for candidate in ordered:
        if len(chosen)>=population: break
        k=topology_key(candidate)
        if k not in used:
            chosen.append(candidate);used.add(k)
    for candidate in ordered:
        if len(chosen)>=population: break
        if candidate is not champion and all(candidate is not x for x in chosen):
            chosen.append(candidate)
    return chosen

def report(state,stats):
    champion=state['champion']
    n,edges=e.complexity(champion)
    return dict(dataset=state['config']['dataset'],generation=state['generation'],
                best_dev_rmse=champion['score'],champion_nodes=n,
                champion_recurrent_edges=edges,champion_parameters=params(champion),
                ewma=state['ewma'],stale_generations=state['stale'],
                growth_bonus=state['bonus'],population_parameters=[params(c) for c in state['population']],
                population_scores=[c['score'] for c in state['population']],
                total_epochs=state['total_epochs'],evaluated=state['evaluated'],
                train_seconds=state['train_seconds'],data_sha256=state['config']['digest'],
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                **stats,history=state['history'])

def run(args):
    e.STOP=False
    signal.signal(signal.SIGTERM,e.stop);signal.signal(signal.SIGINT,e.stop)
    args.run.mkdir(parents=True,exist_ok=True)
    with (args.run/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.dataset=='weekly':
            data,digest,*_=weekly_data(b.ROOT/'data/sunspots-daily.csv')
        else:
            data,digest=monthly_data()
        x,y,tr,dev,actual,mu,sd=data
        ridge=b.regression(x[tr],y[tr],1.)
        stats=dict(train_examples=len(tr),dev_examples=len(dev),
          ridge_dev_rmse=b.rmse(actual[dev],np.maximum(b.apply_reg(x[dev],ridge)*sd+mu,0)),
          persistence_dev_rmse=b.rmse(actual[dev],np.maximum(x[dev,-1]*sd+mu,0)))
        rng=np.random.default_rng(args.seed)
        source_digest=hashlib.sha256(args.seed_checkpoint.read_bytes()).hexdigest() if args.seed_checkpoint else None
        config=dict(version=VERSION,dataset=args.dataset,digest=digest,seed=args.seed,
                    population=args.population,max_width=args.max_width,epochs=args.epochs,
                    patience=args.patience,growth_patience=args.growth_patience,source_digest=source_digest)
        path=args.run/'checkpoint.json'
        if path.exists():
            state=json.loads(path.read_text())
            if state['config']!=config: raise ValueError('incompatible checkpoint')
            rng.bit_generator.state=state['rng']
        else:
            state=dict(config=config,generation=0,population=[],champion=None,ewma=None,stale=0,
                       bonus=0.,total_epochs=0,evaluated=0,train_seconds=0.,history=[])
            if args.seed_checkpoint:
                source=json.loads(args.seed_checkpoint.read_text())
                if args.dataset!='monthly' or source['config']['digest']!=digest:
                    raise ValueError('seed checkpoint requires identical monthly data')
                pop=source['population']
                if any(len(c['mask'])>args.max_width for c in pop): raise ValueError('seed too wide')
                champion=min(pop,key=e.rank)
                hist=source['history']
                last=next(h['generation'] for h in hist if h['best_dev_rmse']==champion['score'])
                stale=source['generation']-last
                state.update(population=pop,champion=champion,ewma=champion['score'],stale=stale,
                             bonus=pressure(champion['score'],champion['score'],stale,args.growth_patience))
        start=time.monotonic()
        previous=state['train_seconds']
        end=state['generation']+args.generations
        print(f"{args.dataset}: {len(tr)} training / {len(dev)} development examples; ridge {stats['ridge_dev_rmse']:.4f}",flush=True)
        while state['generation']<end and not e.STOP and time.monotonic()-start<args.seconds:
            old=state['population']; children=[]
            for i in range(args.population):
                if e.STOP or time.monotonic()-start>=args.seconds: break
                if old:
                    choices=rng.integers(len(old),size=2)
                    parent=min((old[k] for k in choices),
                        key=lambda c:adjusted(c,state['bonus'],args.max_width))
                    model,move=e.mutate(e.unpack(parent),rng,args.max_width)
                else:
                    model,move=e.new_model(rng,min(args.max_width,4+2*i)),'initial'
                result=e.learn(model,data,rng,args.epochs,args.patience)
                if result is None: break
                score,epochs,loss=result
                children.append(e.packed(model,score,epochs,loss,move))
            if len(children)!=args.population: break
            prior=state['champion']
            champ=min(old+children+([prior] if prior else []),key=e.rank)
            best=champ['score']
            ewma=best if state['ewma'] is None else .90*state['ewma']+.10*best
            meaningful=prior is None or best<prior['score']*.999
            stale=0 if meaningful else state['stale']+1
            bonus=pressure(best,ewma,stale,args.growth_patience)
            state.update(champion=champ,ewma=ewma,stale=stale,bonus=bonus,
                         population=survivors(old+children,champ,bonus,args.max_width,args.population))
            state['generation']+=1
            state['total_epochs']+=sum(c['epochs'] for c in children)
            state['evaluated']+=len(children)
            state['train_seconds']=previous+time.monotonic()-start
            state['rng']=rng.bit_generator.state
            state['history'].append(dict(generation=state['generation'],best_dev_rmse=best,
                  ewma=ewma,stale_generations=stale,growth_bonus=bonus,
                  champion_parameters=params(champ),population_parameters=[params(c) for c in state['population']],
                  mutations=[c['mutation'] for c in children],train_seconds=state['train_seconds']))
            e.atomic(path,state);e.atomic(args.run/'progress.json',report(state,stats))
            print(f"generation {state['generation']}: RMSE {best:.6f}; params {params(champ)}; population {[params(c) for c in state['population']]}; bonus {bonus:.3f}",flush=True)
        if state['champion'] and path.exists(): e.atomic(args.run/'progress.json',report(state,stats))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--dataset',choices=['monthly','weekly'],required=True)
    p.add_argument('--seed-checkpoint',type=Path)
    p.add_argument('--seed',type=int,default=2077)
    p.add_argument('--population',type=int,default=4,choices=range(2,9))
    p.add_argument('--max-width',type=int,default=16,choices=range(4,17))
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--patience',type=int,default=15)
    p.add_argument('--growth-patience',type=int,default=15)
    p.add_argument('--generations',type=int,default=1000)
    p.add_argument('--seconds',type=float,default=3600.)
    a=p.parse_args()
    if min(a.epochs,a.patience,a.growth_patience,a.generations,a.seconds)<=0: p.error('positive budgets required')
    run(a)
if __name__=='__main__': main()
