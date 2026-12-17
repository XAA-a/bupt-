"""Check raw graph experiments, evaluate oracle diagnostics, and export every outcome."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit, softmax
from scipy.optimize import linprog
from .contrast import bounds, call, TOL
from .graph_suite import CFG, OUT, ROOT, data, graph, design


def lp(d, edges, law, box):
    eye = np.eye(len(d))
    matrix = eye[edges[:, 0]] - eye[edges[:, 1]]
    ans = []
    for k in [1, -1]:
        res = linprog(k*d, A_eq=matrix, b_eq=logit(law), bounds=box, method='highs',
                      options={'primal_feasibility_tolerance': 1e-10,
                               'dual_feasibility_tolerance': 1e-10})
        assert res.success, res.message
        ans.append(k*res.fun)
    return np.array(ans)


def evaluate(n, name, kind):
    path = OUT / f'{n}_{name}_{kind}.npz'
    with np.load(path, allow_pickle=False) as f:
        assert json.loads(str(f['config'])) == CFG
        edges = f['edges']
        np.testing.assert_array_equal(edges, graph(n, name))
        np.testing.assert_array_equal(f['seeds'], CFG['seeds'])
        np.testing.assert_allclose(f['f'], design(n, kind))
        np.testing.assert_array_equal(f['steps'], np.arange(0, CFG['updates']+1, CFG['log_every']))
        ps = f['probabilities']
        assert ps.dtype == np.float64 and (ps > 0).all()
        np.testing.assert_allclose(ps.sum(-1), 1., atol=1e-13, rtol=0)
        np.testing.assert_allclose(ps[:, 0], 1/n)
        np.testing.assert_allclose(softmax(f['theta']@f['f'].T, axis=1), ps[:, -1])
        for k, seed in enumerate(CFG['seeds']):
            r, p, wins = data(n, edges, seed)
            for key, a in [('reward', r), ('law', p), ('wins', wins)]:
                np.testing.assert_allclose(f[key][k], a, rtol=0, atol=1e-14)
            d = ps[k, -1] - ps[k, 0]
            lo, hi, point, masses = bounds(d, edges, p, CFG['box'])
            wide = bounds(d, edges, p, CFG['wide'])[:2]
            empty = bounds(d, [], [], CFG['box'])[:2]
            ref = lp(d, edges, p, CFG['box'])
            err = np.abs(ref - [lo, hi]).max()
            assert err < 1e-8 and hi - lo < wide[1]-wide[0]+TOL
            assert empty[0] <= lo + TOL and empty[1] >= hi - TOL
            bridge = [np.nan, np.nan]
            if name == 'split':
                bridge = bounds(d, np.vstack([edges, [0, n//2]]),
                                np.append(p, expit(r[0]-r[n//2])), CFG['box'])[:2]
                np.testing.assert_allclose(bridge, d@r, atol=TOL, rtol=0)
            truth = d@r
            assert lo - TOL <= truth <= hi + TOL
            predictions = dict(oracle=call(lo, hi), centered=call(point, point),
                               probe=call(d[0], d[0]), wide=call(*wide), empty=call(*empty))
            row = dict(n=n, graph=name, feature=kind, seed=seed, components=len(masses),
                       net_transfer=np.abs(masses).sum()/2, delta_p0=d[0], reward_change=truth,
                       lower=lo, upper=hi, width=max(0., hi-lo), lp_error=err, point=point,
                       wide_lower=wide[0], wide_upper=wide[1], no_edge_lower=empty[0],
                       no_edge_upper=empty[1], bridge_lower=bridge[0], bridge_upper=bridge[1])
            for key, value in predictions.items():
                row[key] = value
                row[key+'_error'] = int(value != 0 and value != np.sign(truth))
            yield row


def primary_check():
    df = pd.read_csv(ROOT / 'results/runs.csv')
    group = df.query("block == 'primary' and method == 'dpo' and feature == 'coupled' and coverage == 'single' and flip == 0")
    rows = []
    same = None
    for world, subset in group.groupby('reward_world'):
        with np.load(ROOT / subset.raw_path.unique().item()) as a:
            arrays = [a[k] for k in ['counts', 'seeds', 'probabilities', 'reference']]
            if same is None:
                same = arrays
            for x, y in zip(arrays, same):
                np.testing.assert_array_equal(x, y)
            assert arrays[2].shape == (20, 101, 6)
            d = arrays[2][:, -1] - arrays[2][:, 0]
            for s, change in zip(arrays[1], d):
                lo, hi = bounds(change, [(0, 1)], [expit(2.)])[:2]
                truth = change @ a['reward']
                assert lo-TOL <= truth <= hi+TOL
                rows.append(dict(world=world, seed=s, delta=truth, lower=lo, upper=hi))
    assert len(rows) == 60
    paired = pd.DataFrame(rows)
    paired.to_csv(OUT/'primary_pair_check.csv', index=False)
    print(paired.groupby('world').delta.agg(['mean','min','max']))


def main():
    primary_check()
    rows = [r for n in CFG['sizes'] for name in CFG['graphs'] for kind in CFG['features']
            for r in evaluate(n, name, kind)]
    df = pd.DataFrame(rows)
    assert len(df) == 600 and not df.oracle_error.any()
    df.to_csv(OUT/'runs.csv', index=False)
    stats = []
    draw = np.random.default_rng(CFG['bootstrap_seed']).integers(20, size=(CFG['bootstrap'], 20))
    for (n, kind, name), g in df.groupby(['n','feature','graph']):
        other = df[(df.n == n) & (df.feature == kind) & (df.graph == 'cycle')]
        np.testing.assert_array_equal(g.seed, other.seed)
        diff = g.width.to_numpy()-other.width.to_numpy()
        ci = np.quantile(diff[draw].mean(1), [.025, .975])
        row = dict(n=n, feature=kind, graph=name, mean_width=g.width.mean(), sd=g.width.std(),
                   width_minus_cycle=diff.mean(), low=ci[0], high=ci[1],
                   harms=(g.reward_change < 0).sum(), transfer=g.net_transfer.mean())
        for m in ['oracle','centered','probe','wide','empty']:
            row[m+'_calls'] = (g[m] != 0).sum()
            row[m+'_errors'] = g[m+'_error'].sum()
            row[m+'_false_safe'] = ((g[m] == 1) & (g.reward_change < 0)).sum()
        stats.append(row)
    summary = pd.DataFrame(stats)
    summary.to_csv(OUT/'summary.csv', index=False)
    print('Max endpoint discrepancy', df.lp_error.max())
    print(summary[['n','feature','graph','mean_width','low','high','harms','oracle_calls','centered_errors','probe_errors','wide_calls']].to_string(index=False))


if __name__ == '__main__':
    main()
