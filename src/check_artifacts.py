"""Independent artifact integrity checks, separate from training implementation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp

ROOT=Path(__file__).resolve().parents[1]
def main():
    df=pd.read_csv(ROOT/'results/runs.csv')
    manifest=json.loads((ROOT/'configs/suite.json').read_text())
    count=0; max_sum_error=0.; max_parameter_error=0.; max_scalar_error=0.; paired=0
    for job in manifest['jobs']:
        data=None
        for method in job['methods']:
            raw=np.load(ROOT/f'results/raw/{job["id"]}_{method}.npz',allow_pickle=False)
            if data is None:data=raw['counts']
            else:
                np.testing.assert_array_equal(data,raw['counts']);paired+=len(data)
            p=raw['probabilities'];ref=raw['reference'];f=raw['features']; theta=raw['theta'];reward=raw['reward']
            assert p.dtype==np.float64 and f.dtype==np.float64 and theta.dtype==np.float64
            assert np.isfinite(p).all() and (p>0).all()
            max_sum_error=max(max_sum_error,float(abs(p.sum(axis=-1)-1).max()))
            logits=theta@f.T+np.log(ref)
            expected=np.exp(logits-logsumexp(logits,axis=-1,keepdims=True))
            max_parameter_error=max(max_parameter_error,float(abs(expected-p[:,-1]).max()))
            rows=df[(df.batch_id==job['id'])&(df.method==method)].sort_values('seed')
            exact=p[:,-1]@reward
            max_scalar_error=max(max_scalar_error,float(abs(exact-rows.reward.to_numpy()).max()))
            assert len(rows)==len(raw['seeds'])
            count+=len(rows)
    c=pd.read_csv(ROOT/'results/counterfactual.csv')
    for (_,_,step),g in c.groupby(['batch_id','method','step']):
        np.testing.assert_allclose(g[[f'p{i}' for i in range(6)]].to_numpy(),np.repeat(g[[f'p{i}' for i in range(6)]].iloc[:1].to_numpy(),3,axis=0),atol=0,rtol=0)
    assert count==11226
    assert max_sum_error<2e-14 and max_parameter_error<2e-14 and max_scalar_error<2e-14
    result=dict(verdict='PASS',checked_runs=count,paired_method_dataset_checks=paired,
        max_probability_sum_error=max_sum_error,max_saved_parameter_probability_error=max_parameter_error,
        max_csv_expected_reward_error=max_scalar_error,counterfactual_probabilities_identical=True,
        dtype='float64',device='cpu',scope='deterministic artifact checks; not semantic acceptance')
    (ROOT/'results/artifact_checks.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
