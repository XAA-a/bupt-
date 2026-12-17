"""Manifest-driven local CPU batches; each raw artifact includes actual data."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import argparse
import json
import time
import platform
import sys
from pathlib import Path
from itertools import product
import numpy as np
from .core import REWARDS, features, reference, sample_counts, train, geometry_record

ROOT = Path(__file__).resolve().parents[1]
METHODS = dict(dpo=dict(lam=0.,shift=1.),anchor=dict(lam=.1,shift=1.),shift=dict(lam=0.,shift=.95))

def make_manifest():
    jobs=[]
    def add(block, reward='graded', feature='coupled', coverage='single', flip=0., seeds=20, **kw):
        row=dict(block=block,reward=reward,feature=feature,coverage=coverage,flip=flip,
                 seeds=list(range(seeds)),rho=.9,a=2.,normalized=True,good_mass=None,
                 equal=False,deterministic=False,beta=1.,lr=.01,steps=2000,log_every=20,
                 methods=METHODS)
        row.update(kw)
        row['id']=f'{len(jobs):04d}_{block}'
        jobs.append(row)
    for feature in ['independent','coupled']:
        add('mechanism',feature=feature,seeds=1,deterministic=True)
    for r,f,c,n in product(REWARDS,['independent','coupled','low'],['single','exclude2','full'],[0.,.1,.2]):
        add('primary',r,f,c,n)
    for rho,a,c in product([0.,.6,.9],[1.,2.],['single','exclude2','full']):
        add('geometry',rho=rho,a=a,coverage=c)
    for f,c,lr in product(['independent','coupled','low'],['single','exclude2','full'],[.003,.01,.03]):
        add('lr',feature=f,coverage=c,lr=lr)
    for f,c,m in product(['independent','coupled','low'],['single','exclude2','full'],[.2,.5,.8]):
        add('reference',feature=f,coverage=c,good_mass=m)
    for f,c in product(['independent','coupled','low'],['single','exclude2','full']):
        add('equal_edges',feature=f,coverage=c,equal=True)
    for f,c in product(['independent','coupled','low'],['single','exclude2','full']):
        add('unnormalized',feature=f,coverage=c,normalized=False)
    for c,b in product(['single','exclude2','full'],[.5,1.,2.]):
        add('beta',coverage=c,beta=b)
    for c,l in product(['single','exclude2','full'],[0.,.01,.1,1.]):
        add('lambda',coverage=c,methods={'anchor':dict(lam=l,shift=1.)})
    for c,s in product(['single','exclude2','full'],[1.,.95,.8]):
        add('shift',coverage=c,methods={'shift':dict(lam=0.,shift=s)})
    return dict(version=1,device='cpu',dtype='float64',jobs=jobs)

def run(manifest, blocks=None, sanity=False):
    out=ROOT/'results' / ('sanity_raw' if sanity else 'raw')
    out.mkdir(parents=True,exist_ok=True)
    queue_name='sanity_queue.json' if sanity else ('queue_state_'+('-'.join(blocks))+'.json' if blocks else 'queue_state.json')
    queue_path=ROOT/'results'/queue_name
    jobs=[j for j in manifest['jobs'] if blocks is None or j['block'] in blocks]
    if sanity:
        jobs=[next(j for j in jobs if j['block']=='primary' and j['feature']=='coupled')]
    state=dict(backend='local-cpu',jobs={},started=time.time())
    for job in jobs:
        f=features(job['feature'],job['rho'],job['a'],job['normalized'])
        reward=REWARDS[job['reward']]
        ref=reference(reward,job['good_mass'])
        seeds=job['seeds'][:2] if sanity else job['seeds']
        counts=np.stack([sample_counts(reward,job['coverage'],job['flip'],seed,job['equal'],job['deterministic']) for seed in seeds])
        for method,opts in job['methods'].items():
            run_id=job['id']+'_'+method
            target=out/(run_id+'.npz')
            if target.exists():
                with np.load(target,allow_pickle=False) as saved:
                    expected_cfg=dict(job,method=method,**opts)
                    assert json.loads(str(saved['config']))==expected_cfg, f'Config mismatch: {target}'
                    np.testing.assert_array_equal(saved['seeds'],seeds)
                    np.testing.assert_array_equal(saved['counts'],counts)
                    np.testing.assert_array_equal(saved['features'],f)
                    np.testing.assert_array_equal(saved['reference'],ref)
                    assert saved['steps'][-1]==job['steps'], f'Incomplete trajectory: {target}'
                    assert saved['probabilities'].shape==(len(seeds),len(saved['steps']),6)
                    assert np.isfinite(saved['probabilities']).all()
                state['jobs'][run_id]='completed_existing'
                continue
            state['jobs'][run_id]='running'
            queue_path.write_text(json.dumps(state,indent=2))
            t0=time.perf_counter()
            try:
                times,p,loss,theta=train(f,ref,counts,beta=job['beta'],lr=job['lr'],
                    steps=job['steps'],log_every=job['log_every'],**opts)
                cfg=dict(job,method=method,**opts)
                np.savez_compressed(target,steps=times,probabilities=p,loss=loss,theta=theta,
                    counts=counts,seeds=np.array(seeds),features=f,reference=ref,reward=reward,
                    config=json.dumps(cfg),elapsed_seconds=time.perf_counter()-t0)
                state['jobs'][run_id]='completed'
                print(run_id,len(seeds),'runs',round(time.perf_counter()-t0,3),'seconds',flush=True)
            except Exception as exc:
                state['jobs'][run_id]='failed: '+repr(exc)
                queue_path.write_text(json.dumps(state,indent=2))
                raise
            queue_path.write_text(json.dumps(state,indent=2))
    state['finished']=time.time()
    queue_path.write_text(json.dumps(state,indent=2))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--freeze',action='store_true')
    parser.add_argument('--sanity',action='store_true')
    parser.add_argument('--blocks',nargs='+')
    args=parser.parse_args()
    manifest_path=ROOT/'configs/suite.json'
    if args.freeze:
        if manifest_path.exists():
            raise FileExistsError('Frozen manifest already exists')
        manifest=make_manifest()
        manifest_path.write_text(json.dumps(manifest,indent=2))
        env=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),
                 numpy=np.__version__,device='cpu',dtype='float64',processor=platform.processor())
        (ROOT/'results/execution_environment.json').write_text(json.dumps(env,indent=2))
        print('Frozen',len(manifest['jobs']),'batches;',sum(len(j['seeds'])*len(j['methods']) for j in manifest['jobs']),'runs')
        return
    manifest=json.loads(manifest_path.read_text())
    run(manifest,args.blocks,args.sanity)

if __name__=='__main__':
    main()
