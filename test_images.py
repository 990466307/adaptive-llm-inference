import unittest
import torch

from images import DIM, encode, decode, fit_pca
from image_eval import sliced_error


class ImageTests(unittest.TestCase):
    def test_pca_uses_fixed_training_mean_and_basis(self):
        rng = torch.Generator().manual_seed(1)
        x = torch.rand(120, 46, generator=rng)
        p = fit_pca(x)
        z = encode(x, p)
        self.assertEqual(z.shape, (120,DIM))
        torch.testing.assert_close(z.square().mean(), torch.tensor(1.))
        torch.testing.assert_close(p["basis"].T @ p["basis"], torch.eye(DIM), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(encode(x[:1],p), z[:1])
        torch.testing.assert_close(decode(torch.zeros(1,DIM),p), x.mean(0,keepdim=True))

    def test_sliced_distance_is_invariant_to_sample_order(self):
        x = torch.tensor([[0.,1.],[4.,0.],[3.,2.]])
        directions = torch.eye(2)
        self.assertEqual(sliced_error(x, x.flip(0), directions), 0.)
        self.assertEqual(sliced_error(x, x+1, directions), 1.)
