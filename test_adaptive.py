import unittest
import torch
from adaptive import AdaptiveLUT, render
from modules import apply_lut_3d


class AdaptiveTests(unittest.TestCase):
    def test_checkpoint_and_interpolation(self):
        model = AdaptiveLUT().eval()
        model.load_state_dict(torch.load('weights/adaptive.pt', map_location='cpu', weights_only=True))
        x = torch.rand(2, 3, 48, 48)
        x[1] *= .2
        with torch.no_grad():
            table = model(x)
            self.assertTrue(torch.isfinite(table).all())
            self.assertFalse(torch.allclose(table[0], table[1]))
            self.assertTrue(torch.allclose(render(x, table), apply_lut_3d(x, table), atol=1e-6))

    def test_backpropagation(self):
        model = AdaptiveLUT()
        x = torch.rand(2, 3, 48, 48)
        render(x, model(x)).mean().backward()
        for block in [model.encoder[0].weight, model.decoder.bases]:
            self.assertTrue(torch.isfinite(block.grad).all())
            self.assertGreater(block.grad.abs().sum().item(), 0)
