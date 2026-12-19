import itertools
import unittest

import numpy as np
import torch

from evaluate import dp_schedule, reference, refine, rollout, w2_squared
from train import match, sample, Velocity


class Tests(unittest.TestCase):
    def test_assignment(self):
        x = torch.tensor([[0., 1.], [2., 0.], [1., 4.]])
        y = x[[1, 2, 0]]
        torch.testing.assert_close(match(x,y), x)
        self.assertEqual(w2_squared(x, y), 0.)

    def test_dp_global_minimum_for_additive_cost(self):
        rng = np.random.default_rng(1)
        cost = rng.random((9,9))
        widths = dp_schedule(cost, 3)
        nodes = [0]+torch.round(widths.cumsum(0)*8).int().tolist()
        expected = min(cost[0,i]+cost[i,j]+cost[j,8]
                       for i,j in itertools.combinations(range(1,8),2))
        self.assertAlmostEqual(sum(cost[i,j] for i,j in zip(nodes, nodes[1:])), expected)

    def test_budgets(self):
        for mid in [True, False]:
            times = []
            def field(x,t):
                times.append(float(t))
                return torch.ones_like(x)
            x = torch.zeros(4,2)
            k = 2 if mid else 4
            end = rollout(field, x, torch.ones(k)/k, midpoint=mid)
            self.assertEqual(len(times), 4)
            torch.testing.assert_close(end, torch.ones_like(x))

    def test_refinement(self):
        torch.manual_seed(1)
        net = Velocity().requires_grad_(False)
        x = sample("moons", 16, torch.Generator().manual_seed(8))
        path = reference(net, x)
        w = torch.ones(4)/4
        opt = refine(net, path, w)
        self.assertTrue((opt>0).all())
        self.assertAlmostEqual(float(opt.sum()), 1., places=6)
        def error(h):
            return (rollout(net, x, h)-path[-1]).square().sum()
        self.assertLessEqual(error(opt), error(w)+1e-6)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
