"""Generate the comparison-graph panel. All arrays use CPU float64."""
from pathlib import Path
import json
import numpy as np
from scipy.special import expit, softmax

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/graph'
CFG = json.loads((ROOT / 'configs/graph.json').read_text())


def graph(n, name):
    def cycle(start, stop):
        return [(i, i+1) for i in range(start, stop-1)] + [(start, stop-1)]
    if name == 'pair':
        edges = [(0, 1)]
    elif name == 'path':
        edges = [(i, i+1) for i in range(n-1)]
    elif name == 'star':
        edges = [(0, i) for i in range(1, n)]
    elif name == 'cycle':
        edges = cycle(0, n)
    elif name == 'split':
        edges = cycle(0, n//2) + cycle(n//2, n)
    else:
        raise ValueError(name)
    return np.array(edges, dtype=int)


def design(n, features):
    f = np.eye(n)
    if features == 'coupled':
        f[1, :2] = [1.8, 2*np.sqrt(1-.9**2)]
    return f * (np.sqrt(n)/np.linalg.norm(f))


def data(n, edges, seed):
    reward = np.random.default_rng([seed, n, 0]).uniform(-.5, .75, n)
    reward[:2] = [1., 0.]
    i, j = edges.T
    prob = expit(reward[i]-reward[j])
    draws = CFG['draws']
    u = np.random.default_rng([seed, n, 1]).random((n, n, draws))[i, j]
    return reward, prob, (u < prob[:, None]).sum(axis=1)


def fit(f, edges, wins):
    """Batch exact binary-logistic updates by undirected edge."""
    i, j = edges.T
    diff = f[i] - f[j]
    theta = np.zeros((len(wins), f.shape[1]))
    steps = np.arange(0, CFG['updates']+1, CFG['log_every'])
    assert steps[-1] == CFG['updates']
    history = []
    for t in range(CFG['updates']+1):
        if t % CFG['log_every'] == 0:
            history.append(softmax(theta @ f.T, axis=1))
        if t < CFG['updates']:
            residual = expit(theta @ diff.T) - wins / CFG['draws']
            theta -= CFG['lr'] / len(edges) * (residual @ diff)
    p = np.stack(history, axis=1)
    assert np.isfinite(p).all() and (p > 0).all()
    return dict(theta=theta, probabilities=p, steps=steps)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for n in CFG['sizes']:
        for name in CFG['graphs']:
            edges = graph(n, name)
            rewards, laws, wins = map(np.stack, zip(*(data(n, edges, s) for s in CFG['seeds'])))
            for kind in CFG['features']:
                f = design(n, kind)
                state = fit(f, edges, wins)
                path = OUT / f'{n}_{name}_{kind}.npz'
                np.savez_compressed(path, **state, f=f, edges=edges, reward=rewards,
                                    law=laws, wins=wins, seeds=CFG['seeds'], config=json.dumps(CFG))
                print(path.name, len(wins))


if __name__ == '__main__':
    main()
