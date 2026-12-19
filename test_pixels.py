import unittest

import torch

from evaluate import rollout
from pixel_metrics import feature_distance, heldout_indices
from pixel_solver import two_stage, TEST_N
from pixel_train import PixelFlow


class PixelTests(unittest.TestCase):
    def test_pixel_model_times_and_gradients(self):
        torch.manual_seed(5)
        model = PixelFlow().requires_grad_(False)
        x = torch.randn(3,784)
        scalar = model(x,.4)
        self.assertEqual(scalar.shape, x.shape)
        torch.testing.assert_close(scalar,model(x,torch.full((3,1),.4)))
        logits = torch.tensor([0.,0.],requires_grad=True)
        stages = torch.tensor([.5,.6],requires_grad=True)
        two_stage(model,x,logits.softmax(0),stages).square().mean().backward()
        for variable in (logits,stages):
            self.assertTrue(torch.isfinite(variable.grad).all())
            self.assertGreater(variable.grad.norm().item(),0.)

    def test_budget_and_midpoint(self):
        calls = []
        def field(x,t):
            calls.append(t)
            return x*x+t
        h = torch.tensor([.3,.7])
        x = torch.zeros(1,3)
        out = two_stage(field,x,h,torch.tensor([.5,.5]))
        self.assertEqual(len(calls),4)
        torch.testing.assert_close(out,rollout(field,x,h,midpoint=True))

    def test_second_order_integrates_linear_time(self):
        x = torch.zeros(2,3)
        for stage in (.25,.45,.5,2/3,1.):
            y = two_stage(lambda x,t: torch.ones_like(x)*t,x,
                          torch.tensor([.2,.8]),torch.tensor([stage,stage]))
            torch.testing.assert_close(y,x+.5)

    def test_frechet_translation(self):
        f = torch.randn(128,12)
        self.assertAlmostEqual(feature_distance(f,f.flip(0)),0.,places=6)
        self.assertAlmostEqual(feature_distance(f,f+1),12.,places=4)

    def test_disjoint_test_subset(self):
        idx = heldout_indices()
        self.assertEqual(len(idx.unique()),TEST_N)
        for s in range(3):
            order = torch.randperm(10000,generator=torch.Generator().manual_seed(30000+s))
            self.assertFalse(torch.isin(idx, order[:2048]).any())
