"""Fit a 3D LUT from aligned RGB correspondences using sparse least squares."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def interpolation(rgb, side):
    """Sparse trilinear weights. Cube rows are stored red-fastest."""
    x = np.asarray(rgb, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite Nx3 samples")
    if not 2 <= side <= 33 or x.min() < 0 or x.max() > 1:
        raise ValueError("Expected a 2..33 grid and normalized RGB samples")
    location = x * (side - 1)
    lower = np.minimum(location.astype(int), side - 2)
    frac = location - lower
    offsets = np.array(list(product(range(2), repeat=3)))
    indices = (lower[:, None, :] + offsets) @ [1, side, side**2]
    weights = np.where(offsets, frac[:, None, :], 1 - frac[:, None, :]).prod(axis=2)
    return sparse.csr_matrix((weights.ravel(), indices.ravel(), np.arange(0, 8*len(x)+1, 8)),
                             shape=(len(x), side**3))


def curvature(side):
    """Penalize bending but preserve linear ramps."""
    e = sparse.eye(side)
    d = sparse.diags([1., -2., 1.], [0, 1, 2], shape=(side - 2, side))
    return sparse.vstack([sparse.kron(sparse.kron(a, b), c)
                          for a, b, c in ((e, e, d), (e, d, e), (d, e, e))]).tocsr()


def fit(x, y, side=9, smooth=0.02):
    y = np.asarray(y, dtype=float)
    a = interpolation(x, side)
    if y.shape != np.shape(x) or not np.isfinite(y).all() or y.min() < 0 or y.max() > 1:
        raise ValueError("Expected matching normalized RGB targets")
    if smooth < 0 or not np.isfinite(smooth):
        raise ValueError("Invalid smoothing strength")
    identity = np.indices((side,) * 3).reshape(3, -1)[::-1].T / (side - 1)
    normal = a.T @ a + 1e-6 * sparse.eye(side**3)
    if smooth:
        d = curvature(side)
        normal += smooth * (d.T @ d)
    residual = spsolve(normal.tocsc(), a.T @ (y - a @ identity))
    return np.clip(identity + residual, 0, 1)


def save(path, cube, side=9):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savetxt(path, cube, fmt="%.8f", header=f"LUT_3D_SIZE {side}", comments="")


def look(x, name):
    y = x @ [0.2126, 0.7152, 0.0722]
    if name == "ember":
        out = x ** [0.74, 1.06, 1.44] * [1.04, 1, .93] + [0.04, 0.01, 0.025]
    elif name == "lagoon":
        out = (x ** [1.35, .91, .85]) * [.88, 1.02, .99] + [0, .045, .025]
    elif name == "silver":
        out = (y[:, None] ** 1.15) * [.94, .98, 1.04] + .018
    else:
        raise ValueError(name)
    return np.clip(out, 0, 1)


def benchmark():
    rng = np.random.default_rng(11)
    x = rng.random((2304, 3))
    test = rng.random((32768, 3))
    a = interpolation(test, 9)
    for name in ["ember", "lagoon", "silver"]:
        target, reference = look(x, name), look(test, name)
        for smooth in [0, 0.02]:
            cube = fit(x, target, smooth=smooth)
            if smooth:
                path = Path(__file__).resolve().parent / "docs" / (name + ".cube")
                save(path, cube)
                cube = np.loadtxt(path, skiprows=1)
            mse = np.mean((a @ cube - reference) ** 2)
            print(f"{name:7}  curvature={smooth:.2f}   PSNR={-10*np.log10(mse):.2f} dB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, help="NumPy archive with source and target Nx3 arrays")
    parser.add_argument("--out", type=Path, default=Path("outputs/calibrated.cube"))
    args = parser.parse_args()
    if args.pairs:
        with np.load(args.pairs, allow_pickle=False) as data:
            save(args.out, fit(data["source"], data["target"]))
    else:
        benchmark()
