from pathlib import Path
import tempfile
import unittest
import torch
from lut_io import load_cube, save_cube_lut, resample_lut
from modules import apply_lut_3d, create_identity_lut, GAN3DLUTGenerator, StyleEncoder


class LutTest(unittest.TestCase):
    def test_multi_reference_blend(self):
        from export_lut import mean_table
        grid = create_identity_lut(5)
        def generate(z, identity):
            return ((1-z)*identity + z*identity.flip(-1))[None]
        values = [torch.tensor(.2), torch.tensor(.8)]
        merged = mean_table(torch.nn.Identity(), generate, grid, iter(values))
        torch.testing.assert_close(merged, .5*(grid + grid.flip(-1)))
        with self.assertRaises(ValueError):
            mean_table(torch.nn.Identity(), generate, grid, [])

    def test_red_changes_first(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "identity.cube"
            grid = create_identity_lut(2)
            save_cube_lut(grid, file)
            self.assertEqual(list(map(float, file.read_text().splitlines()[2].split())), [1, 0, 0])
            torch.testing.assert_close(load_cube(file), grid)
            torch.testing.assert_close(resample_lut(load_cube(file), 5), create_identity_lut(5))

    def test_batch_and_gradient(self):
        identity = create_identity_lut(5)
        lut = torch.stack([identity, identity.flip(-1)]).requires_grad_()
        x = torch.rand(2, 3, 12, 16)
        y = apply_lut_3d(x, lut)
        torch.testing.assert_close(y[0], x[0])
        torch.testing.assert_close(y[1], x[1].flip(0))
        y.sum().backward()
        self.assertGreater(lut.grad.abs().sum().item(), 0)

    def test_untrained_decoder(self):
        encoder = StyleEncoder(latent_dim=8, pretrained=False).eval()
        generator = GAN3DLUTGenerator(latent_dim=8, base_channels=32, size=9)
        with torch.no_grad():
            z = encoder(torch.rand(1, 3, 64, 64))
            lut = generator(z, create_identity_lut(9))
        self.assertEqual(tuple(lut.shape), (1, 9, 9, 9, 3))
        torch.testing.assert_close(lut[0, 0, 0, 0], torch.zeros(3))
        torch.testing.assert_close(lut[0, -1, -1, -1], torch.ones(3))

    def test_reject_truncated_grid(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "bad.cube"
            file.write_text("LUT_3D_SIZE 2\n0 0 0\n")
            with self.assertRaises(ValueError):
                load_cube(file)


class TrainingLossTest(unittest.TestCase):
    def test_linear_grid_and_mask(self):
        from modules.losses import curvature_loss, labeled_l1
        grid = create_identity_lut(5)[None, ...]
        self.assertEqual(curvature_loss(grid).item(), 0)
        self.assertGreater(curvature_loss(grid.square()).item(), 0)
        x = torch.ones(2, 3, 3, 3, 3, requires_grad=True)
        loss = labeled_l1(x, torch.zeros_like(x), torch.tensor([1, 0]))
        self.assertEqual(loss.item(), 1)
        loss.backward()
        self.assertEqual(x.grad[1].abs().sum().item(), 0)
