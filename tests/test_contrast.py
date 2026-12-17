import unittest
import numpy as np
from scipy.special import expit
from src.contrast import bounds, call
from src.graph_suite import CFG, data, design, fit, graph
from src.core import train


class ContrastTests(unittest.TestCase):
    def test_mass_and_box(self):
        edges = [(0, 1), (2, 3)]
        p = expit([1., -1.])
        lo, hi, _, m = bounds([.1, -.1, 0, 0], edges, p)
        np.testing.assert_allclose([lo, hi, *m], [.1, .1, 0, 0])
        lo, hi, _, m = bounds([.1, 0, -.1, 0], edges, p)
        np.testing.assert_allclose([lo, hi], [-.1, .3])
        self.assertEqual(call(lo, hi), 0)
        # Saturation can identify a contrast even with nonzero component masses.
        lo, hi, _, _ = bounds([.1, 0, -.1, 0], edges, p, (0., 1.))
        np.testing.assert_allclose([lo, hi], [.1, .1])
        np.testing.assert_allclose(bounds([-.1, .1], [], [])[:2], [-.3, .3])

    def test_infeasible(self):
        with self.assertRaises(ValueError):
            bounds([0., 0., 0.], [(0, 1), (1, 2), (0, 2)], [.5, .5, .7])
        with self.assertRaises(ValueError):
            bounds([0., 0.], [(0, 1)], expit([4.]))

    def test_graphs_and_bridge(self):
        for n in CFG['sizes']:
            d = np.zeros(n)
            d[0], d[-1] = .1, -.1
            for name in ['cycle', 'split']:
                edges = graph(n, name)
                np.testing.assert_array_equal(np.bincount(edges.ravel()), np.full(n, 2))
                r, p, _ = data(n, edges, 1)
                lo, hi, _, m = bounds(d, edges, p)
                self.assertEqual(len(m), 1 if name == 'cycle' else 2)
                if name == 'split':
                    self.assertGreater(hi-lo, .1)
                    e = np.vstack([edges, [0, n//2]])
                    lo, hi, *_ = bounds(d, e, np.append(p, expit(r[0]-r[n//2])))
                np.testing.assert_allclose([lo, hi], [d@r]*2, atol=1e-12)

    def test_matches_primary_optimizer(self):
        edges = graph(6, 'split')
        f = design(6, 'coupled')
        wins = data(6, edges, 2)[2]
        count = np.zeros((6, 6), int)
        i, j = edges.T
        count[i, j], count[j, i] = wins, CFG['draws'] - wins
        _, p, _, theta = train(f, np.ones(6)/6, count)
        result = fit(f, edges, wins[None])
        np.testing.assert_allclose(p, result['probabilities'], atol=1e-13, rtol=0)
        np.testing.assert_allclose(theta, result['theta'], atol=1e-13, rtol=0)
