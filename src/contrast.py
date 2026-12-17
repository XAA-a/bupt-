"""Sharp policy-contrast bounds from exact Bradley--Terry edge probabilities."""
import numpy as np
from scipy.special import logit

TOL = 1e-10


def bounds(delta, edges, probability, box=(-1., 2.)):
    """Return sharp lower/upper bounds, centered plug-in value and component masses.

    Neither the generating rewards nor the realized comparison counts are inputs.
    Exact population edge laws must be cycle consistent. Isolates count as components.
    """
    d = np.asarray(delta, dtype=np.float64)
    p = np.asarray(probability, dtype=np.float64)
    low, high = box
    if d.ndim != 1 or not d.size or not np.isfinite(d).all() or abs(d.sum()) > TOL:
        raise ValueError('Expected a finite, zero-sum policy contrast')
    if p.shape != (len(edges),) or not np.all((p > 0) & (p < 1)):
        raise ValueError('One interior probability per edge required')
    if not np.isfinite(box).all() or low > high:
        raise ValueError('Empty or nonfinite reward box')
    adj = [[] for _ in d]
    for (i, j), z in zip(edges, logit(p)):
        if not 0 <= i < d.size or not 0 <= j < d.size or i == j:
            raise ValueError('Invalid comparison edge')
        adj[i].append((j, -z))
        adj[j].append((i, z))
    potential = np.full(d.size, np.nan)
    lower = upper = centered = 0.
    masses = []
    for root in range(d.size):
        if np.isfinite(potential[root]):
            continue
        potential[root] = 0.
        nodes = [root]
        for i in nodes:
            for j, step in adj[i]:
                value = potential[i] + step
                if np.isnan(potential[j]):
                    potential[j] = value
                    nodes.append(j)
                elif abs(potential[j] - value) > TOL:
                    raise ValueError('Cycle-inconsistent edge law')
        s = potential[nodes]
        a, b = low - s.min(), high - s.max()
        if a > b + TOL:
            raise ValueError('Infeasible reward constraints')
        weights = d[nodes]
        mass = weights.sum()
        masses.append(mass)
        base = weights @ s
        lower += base + min(a * mass, b * mass)
        upper += base + max(a * mass, b * mass)
        centered += base - mass * s.mean()
    return float(lower), float(upper), float(centered), np.array(masses)


def call(lo, hi):
    """Positive for gain, negative for harm, zero for abstention."""
    return 1 if lo > TOL else -1 if hi < -TOL else 0
