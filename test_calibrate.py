import unittest
import numpy as np
from calibrate import interpolation, curvature, fit, look


class CalibrationTests(unittest.TestCase):
    def test_affine(self):
        x = np.random.default_rng(3).random((300, 3))
        grid = np.indices((5,)*3).reshape(3,-1)[::-1].T / 4
        np.testing.assert_allclose(interpolation(x, 5) @ grid, x, atol=1e-7)
        np.testing.assert_allclose(curvature(5) @ grid, 0, atol=1e-7)

    def test_unseen_colors(self):
        rng = np.random.default_rng(11)
        x, t = rng.random((2304, 3)), rng.random((512, 3))
        a = interpolation(t, 9)
        for name in ["ember", "lagoon", "silver"]:
            y = look(x, name)
            errors = [np.mean((a @ fit(x, y, smooth=s) - look(t, name))**2)
                      for s in [0, .02]]
            self.assertLess(errors[1], errors[0])

    def test_reject_outside_domain(self):
        with self.assertRaises(ValueError):
            interpolation([[1.1, 0, 0]], 9)
