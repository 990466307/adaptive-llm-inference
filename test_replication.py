import unittest

import torch

from image_eval import rng
from pixel_metrics import test_partition as partition
from pixel_solver import two_stage
from pixel_train import DIR, folder
from replicate import paired_summary


class ReplicationTests(unittest.TestCase):
    def test_partition_excludes_both_previous_experiments(self):
        main, fresh = partition()
        self.assertEqual((len(main), len(fresh)), (1024, 933))
        used = set()
        for seed in range(3):
            used.update(torch.randperm(10000, generator=rng(30000+seed))[:2048].tolist())
        remaining = sorted(set(range(10000))-used)
        self.assertEqual(sorted(main.tolist()+fresh.tolist()), remaining[3072:])
        torch.testing.assert_close(main, partition()[0])

    def test_separate_outputs(self):
        self.assertEqual(folder(0), DIR)
        self.assertEqual(len({folder(i) for i in range(3)}), 3)

    def test_equal_weight_per_model(self):
        rows = [dict(dataset="mnist", solver=solver, seed=i, error=value)
                for solver, values in [("midpoint", [2, 10, 100]), ("both", [1, 10, 150])]
                for i, value in enumerate(values)]
        summary = list(paired_summary(rows, ["error"]))[1]
        self.assertAlmostEqual(summary["gain_pct"], 0)
        self.assertAlmostEqual(summary["gain_sd"], 50)
        self.assertEqual(summary["wins"], 1)
        for bad in [rows[:-1], rows+rows[-1:]]:
            with self.assertRaises(ValueError):
                list(paired_summary(bad, ["error"]))

    def test_internal_times_and_budget(self):
        times = []
        def velocity(x, t):
            times.append(float(t))
            return torch.ones_like(x)
        x = torch.zeros(2, 3)
        out = two_stage(velocity, x, torch.tensor([.4, .6]), torch.tensor([.35, .8]))
        torch.testing.assert_close(out, x+1)
        torch.testing.assert_close(torch.tensor(times), torch.tensor([0., .14, .4, .88]))
