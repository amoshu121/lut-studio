import torch

def lut_tv_loss(lut: torch.Tensor) -> torch.Tensor:
    """
    lut: [B,N,N,N,3] 3D Total Variation smoothing
    """
    loss = 0.0
    loss = loss + (lut[:, 1:, :, :, :] - lut[:, :-1, :, :, :]).abs().mean()
    loss = loss + (lut[:, :, 1:, :, :] - lut[:, :, :-1, :, :]).abs().mean()
    loss = loss + (lut[:, :, :, 1:, :] - lut[:, :, :, :-1, :]).abs().mean()
    return loss


def lut_identity_loss(
    lut: torch.Tensor,
    identity_lut: torch.Tensor,
    shadow_thresh: float = 0.2,
    shadow_boost: float = 3.0,
) -> torch.Tensor:
    """
    lut: [B,N,N,N,3]
    identity_lut: [N,N,N,3]
    shadow_thresh: luminance threshold to upweight dark bins
    shadow_boost: extra weight applied to bins darker than shadow_thresh
    """
    target = identity_lut.to(lut.device).unsqueeze(0)  # [1,N,N,N,3]

    # Upweight dark bins so the LUT stays faithful in shadows
    luma = (identity_lut.to(lut.device) *
            torch.tensor([0.299, 0.587, 0.114], device=lut.device)).sum(-1)  # [N,N,N]
    shadow_mask = (luma < shadow_thresh).float()
    weight = (1.0 + shadow_boost * shadow_mask).unsqueeze(0).unsqueeze(-1)  # [1,N,N,N,1]

    return ((lut - target).abs() * weight).mean()


def curvature_loss(lut: torch.Tensor) -> torch.Tensor:
    """Penalize bending while leaving affine RGB transforms unpenalized."""
    if min(lut.shape[1:4]) < 3:
        return lut.sum() * 0
    return sum(lut.diff(n=2, dim=i).square().mean() for i in (1, 2, 3))


def labeled_l1(predicted, target, mask):
    """Normalize by the number of labeled samples in a mixed batch."""
    selected = mask.reshape(-1).bool()
    if not selected.any():
        return predicted.sum() * 0
    return (predicted[selected] - target[selected]).abs().mean()
