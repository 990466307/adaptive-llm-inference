import unittest
import torch

from clocks import Clock, geometry, warp
from evaluate import reference, rollout, refine


class ClockTests(unittest.TestCase):
    def test_endpoints_and_speed(self):
        t = torch.linspace(0,1,65, requires_grad=True)
        tau,speed = warp(t,.75)
        self.assertEqual(tau[0].item(),0.)
        self.assertAlmostEqual(tau[-1].item(),1.,places=6)
        self.assertTrue((tau.diff()>0).all())
        torch.testing.assert_close(speed,torch.autograd.grad(tau.sum(),t)[0])
        with self.assertRaises(ValueError):
            Clock(None,1.1)

    def test_same_line_different_speed(self):
        x = torch.zeros(8,2)
        field = lambda x,t: torch.ones_like(x)
        original = reference(field,x)
        warped = reference(Clock(field,.75),x)
        torch.testing.assert_close(original[-1],warped[-1])
        self.assertAlmostEqual(geometry(original)[0],geometry(warped)[0],places=6)
        self.assertGreater(geometry(warped)[1],geometry(original)[1]+.1)

    def test_midpoint_refinement(self):
        field = lambda x,t: x*(1+t)
        x = torch.ones(8,2)
        path = reference(field,x)
        h = torch.tensor([.5,.5])
        opt = refine(field,path,h,midpoint=True)
        def error(widths):
            return (rollout(field,x,widths,midpoint=True)-path[-1]).square().mean()
        self.assertLessEqual(error(opt),error(h)+1e-6)
        self.assertAlmostEqual(float(opt.sum()),1.,places=6)
