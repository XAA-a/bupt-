"""Rebuild all scalar summaries from real trajectories, never chosen checkpoints."""
import json
import argparse
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from .core import REWARDS, metrics, geometry_record

ROOT=Path(__file__).resolve().parents[1]
METRICS=['reward','good_mass','probe_margin','kl','entropy','bt_ce','objective','ideal_gap']+[f'p{i}' for i in range(6)]
KEYS=['block','reward_world','feature','coverage','flip','rho','a','normalized','good_mass_ref','equal','beta','lr','lam','shift']

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--sanity',action='store_true')
    args=parser.parse_args()
    output=ROOT/'results'/('sanity_analysis' if args.sanity else '')
    output.mkdir(parents=True,exist_ok=True)
    rows=[]; matched=[]; geometry=[]; counter=[]
    raw_dir=ROOT/'results'/('sanity_raw' if args.sanity else 'raw')
    for file in sorted(raw_dir.glob('*.npz')):
        with np.load(file,allow_pickle=False) as raw:
            cfg=json.loads(str(raw['config'])); p=raw['probabilities']; seeds=raw['seeds']; steps=raw['steps']
            ref=raw['reference']; reward=raw['reward']; f=raw['features']
            base={k:cfg[k] for k in ['block','feature','coverage','flip','rho','a','normalized','equal','beta','lr','lam','shift','method']}
            base.update(reward_world=cfg['reward'],good_mass_ref=-1. if cfg['good_mass'] is None else cfg['good_mass'],batch_id=cfg['id'],raw_path=file.relative_to(ROOT).as_posix())
            ms=metrics(p,reward,ref,cfg['beta'])
            for i,seed in enumerate(seeds):
                row=dict(base,seed=int(seed),n_comparisons=int(raw['counts'][i].sum()),step=int(steps[-1]),loss=float(raw['loss'][i,-1]))
                row.update({k:float(v[i,-1]) for k,v in ms.items()})
                row.update(delta_p0=float(p[i,-1,0]-ref[0]),delta_reward=float(ms['reward'][i,-1]-ref@reward))
                rows.append(row)
                for target in [.01,.05,.10]:
                    crossing=np.flatnonzero(ms['kl'][i]>=target)
                    ix=int(crossing[0]) if len(crossing) else None
                    tol=max(.002,.05*target)
                    status='unreached' if ix is None else ('matched' if abs(ms['kl'][i,ix]-target)<=tol else 'overshoot')
                    mrow=dict(base,seed=int(seed),target=target,tolerance=tol,status=status,step=np.nan if ix is None else int(steps[ix]))
                    mrow.update({k:np.nan if ix is None else float(v[i,ix]) for k,v in ms.items()})
                    matched.append(mrow)
            if cfg['method']=='dpo':
                rec=geometry_record(f,reward,ref,cfg['beta'])
                geometry.append(dict(base,**rec))
            if cfg['block']=='mechanism':
                for world,r in REWARDS.items():
                    cm=metrics(p[0],r,ref,cfg['beta'])
                    for t,step in enumerate(steps):
                        cr=dict(base,counterfactual_world=world,step=int(step))
                        cr.update({k:float(v[t]) for k,v in cm.items()})
                        counter.append(cr)
    if not rows:
        raise RuntimeError(f'No raw evidence in {raw_dir}; run experiments first')
    df=pd.DataFrame(rows)
    df.to_csv(output/'runs.csv',index=False)
    pd.DataFrame(matched).to_csv(output/'matched_kl.csv',index=False)
    pd.DataFrame(geometry).to_csv(output/'geometry.csv',index=False)
    pd.DataFrame(counter).to_csv(output/'counterfactual.csv',index=False)
    summary=[]
    for keys,g in df.groupby(KEYS+['method'],dropna=False,sort=False):
        item=dict(zip(KEYS+['method'],keys)); item['n']=len(g)
        for col in METRICS+['delta_p0','delta_reward']:
            item[col+'_mean']=g[col].mean()
            item[col+'_std']=g[col].std(ddof=1) if len(g)>1 else np.nan
        summary.append(item)
    pd.DataFrame(summary).to_csv(output/'summary.csv',index=False)
    effects=[]
    # batch_id fixes every stochastic scenario and all method-independent options.
    rng=np.random.default_rng(20261215)
    for batch,g in df[df.block!='mechanism'].groupby('batch_id',sort=True):
        methods=[m for m in ['dpo','anchor','shift'] if m in set(g.method)]
        for baseline,method in combinations(methods,2):
            left=g[g.method==baseline].set_index('seed').sort_index()
            right=g[g.method==method].set_index('seed').sort_index()
            assert left.index.equals(right.index)
            diff=right[METRICS].to_numpy()-left[METRICS].to_numpy()
            boot=rng.integers(len(diff),size=(10000,len(diff)))
            means=diff[boot].mean(axis=1)
            ci=np.quantile(means,[.025,.975],axis=0)
            for j,col in enumerate(METRICS):
                effects.append(dict(batch_id=batch,baseline=baseline,method=method,metric=col,n=len(diff),
                    mean_difference=float(diff[:,j].mean()),std_difference=float(diff[:,j].std(ddof=1)),
                    ci_low=float(ci[0,j]),ci_high=float(ci[1,j])))
    pd.DataFrame(effects).to_csv(output/'paired_effects.csv',index=False)
    mk=pd.DataFrame(matched); pairs=[]
    for (batch,target),g in mk[mk.block!='mechanism'].groupby(['batch_id','target'],sort=True):
        methods=[m for m in ['dpo','anchor','shift'] if m in set(g.method)]
        for baseline,method in combinations(methods,2):
            l=g[(g.method==baseline)&(g.status=='matched')].set_index('seed')
            r=g[(g.method==method)&(g.status=='matched')].set_index('seed')
            ix=l.index.intersection(r.index)
            pairs.append(dict(batch_id=batch,target=target,baseline=baseline,method=method,
                n_available=len(g[g.method==baseline]),n_paired=len(ix),
                mean_reward_difference=(r.loc[ix,'reward']-l.loc[ix,'reward']).mean(),
                mean_step_difference=(r.loc[ix,'step']-l.loc[ix,'step']).mean(),
                mean_absolute_step_difference=(r.loc[ix,'step']-l.loc[ix,'step']).abs().mean()))
    pd.DataFrame(pairs).to_csv(output/'matched_kl_pairs.csv',index=False)
    manifest=json.loads((ROOT/'configs/suite.json').read_text())
    expected=sum(len(j['seeds'])*len(j['methods']) for j in manifest['jobs'])
    if not args.sanity:
        assert len(df)==expected,(len(df),expected)
        assert len(df[df.block=='primary'])==4860
    assert np.isfinite(df[METRICS].to_numpy()).all()
    status=dict(total_runs=len(df),primary_runs=len(df[df.block=='primary']),
        control_runs=len(df[~df.block.isin(['primary','mechanism'])]),deterministic_runs=len(df[df.block=='mechanism']),
        raw_batches=len(list(raw_dir.glob('*.npz'))),all_finite=True,
        bootstrap_draws=10000,bootstrap_seed=20261215,seed_unit=True,
        block_counts={k:int(v) for k,v in df.block.value_counts().items()})
    (output/'completeness.json').write_text(json.dumps(status,indent=2))
    print(json.dumps(status,indent=2))

if __name__=='__main__': main()
