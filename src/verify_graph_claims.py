"""Recompute numerical statements and generated table rows from the saved graph evidence."""
import json
import numpy as np
import pandas as pd
from .graph_suite import OUT, CFG


def main():
    df = pd.read_csv(OUT/'runs.csv')
    table = pd.read_csv(OUT/'table.csv').set_index('graph')
    assert table.index.is_unique and len(table) == 6
    claims = []

    def check(label, value, digits):
        display = f'{value:.{digits}f}'
        claims.append(dict(label=label, raw=float(value), display=display))

    assert len(df) == 600 and df.lp_error.max() < 1e-8
    assert not (df.reward_change == 0).any()
    for key in ['oracle', 'wide', 'empty']:
        assert not df[key+'_error'].any()
    assert (df['empty']==0).all()
    for name in ['pair','path','star','cycle','split','all']:
        g = df if name == 'all' else df[df.graph == name]
        row = table.loc[name]
        assert row.runs == len(g) and row.losses == (g.reward_change < 0).sum()
        for method in ['probe','centered','oracle','wide']:
            pred = g[method]
            wrong = int((pred*g.reward_change < 0).sum())
            calls = int((pred != 0).sum())
            assert row[method+'_errors'] == wrong and row[method+'_calls'] == calls
    connected = df.components == 1
    assert (df[connected].width < 1e-10).all()
    assert (df[~connected].width > 1e-10).all()
    split = df.query("graph=='split'")
    np.testing.assert_allclose(split.bridge_lower, split.reward_change, atol=1e-10, rtol=0)
    np.testing.assert_allclose(split.bridge_upper, split.reward_change, atol=1e-10, rtol=0)
    for label, value in [('cases',len(df)), ('losses',(df.reward_change<0).sum()),
                         ('resolved',(df.oracle != 0).sum())]:
        check(label,value,0)
    for label, value in [
        ('connected decisions',(df[connected].oracle != 0).sum()),
        ('disconnected gains',(df[~connected].oracle == 1).sum()),
        ('undecided losses',((df.oracle==0)&(df.reward_change<0)).sum()),
        ('undecided gains',((df.oracle==0)&(df.reward_change>0)).sum()),
        ('gains',(df.oracle==1).sum()), ('wide calls',(df.wide!=0).sum()),
        ('probe false alarms',((df.probe<0)&(df.reward_change>0)).sum()),
        ('bridge decisions added',(split.oracle==0).sum())]:
        check(label,value,0)
    assert (df.oracle != 0).sum() == 487
    assert (df.reward_change < 0).sum() == 55
    assert (df[~connected].oracle == 1).sum() == 127
    assert ((df.oracle == 0) & (df.reward_change < 0)).sum() == 54
    assert (split.oracle==0).sum() == 19
    assert (df.oracle==-1).sum()==1 and (df[~connected].oracle==-1).sum()==0
    assert ((df.probe>0)&(df.reward_change<0)).sum()==1
    sample = split[split.reward_change<0].squeeze()
    assert (sample['n'],sample.feature,sample.seed)==(6,'coupled',18)
    for col in ['lower','upper','point','delta_p0','reward_change']:
        check('seed 18 '+col,abs(sample[col]) if col=='reward_change' else sample[col],5)
    idx = np.random.default_rng(CFG['bootstrap_seed']).integers(20,size=(10000,20))
    for kind in CFG['features']:
        def widths(name):
            return df[(df.feature==kind) & (df.n==6) & (df.graph==name)].sort_values('seed').width.to_numpy()
        diff = widths('split')-widths('cycle')
        for q, value in zip(['mean','lower','upper'],[diff.mean(),*np.quantile(diff[idx].mean(1),[.025,.975])]):
            check(kind+' width '+q,value,4)
    check('n50 coupled',split.query("n==50 and feature=='coupled'").width.mean(),5)
    paired = pd.read_csv(OUT/'primary_pair_check.csv')
    for world, g in paired.groupby('world'):
        assert len(g)==20 and g.delta.gt(0).nunique()==1
        check(world+' change',g.delta.mean(),6)
    for key in ['lower','upper']:
        check('mean '+key,paired[key].mean(),6)
    out = dict(scope='Graph table and selected numerical statements, deterministic checks',
               table_rows=6, max_lp_discrepancy=df.lp_error.max(), checks=claims)
    (OUT/'checks.json').write_text(json.dumps(out,indent=2))
    print('Verified graph table and exported',len(claims),'diagnostics')


if __name__=='__main__':
    main()
