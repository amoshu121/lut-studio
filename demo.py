"""Fit a small 3D LUT to a synthetic tone curve. No images or weights needed."""
import torch
from lut_io import save_cube_lut, load_cube
from modules import apply_lut_3d, create_identity_lut


def main():
    torch.manual_seed(11)
    rgb = torch.rand(1, 3, 48, 48)
    target = rgb.pow(torch.tensor([0.85, 1.0, 1.2]).view(1, 3, 1, 1))
    grid = create_identity_lut(9).unsqueeze(0).requires_grad_()
    opt = torch.optim.Adam([grid], lr=0.025)
    for step in range(80):
        opt.zero_grad()
        loss = (apply_lut_3d(rgb, grid) - target).square().mean()
        if step == 0:
            print(f"Initial MSE {loss.item():.7f}")
        loss.backward()
        opt.step()
        with torch.no_grad():
            grid.clamp_(0, 1)
    save_cube_lut(grid[0], "outputs/warm.cube")
    out = apply_lut_3d(rgb, load_cube("outputs/warm.cube").unsqueeze(0))
    print(f"Reloaded MSE {(out - target).square().mean().item():.7f}")


if __name__ == "__main__":
    main()
