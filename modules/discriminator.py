import torch
import torch.nn as nn


def _make_norm(norm: str, num_features: int) -> nn.Module:
    """Build a normalization layer by name. InstanceNorm is the safe default for
    batch_size==1 training (BatchNorm degenerates with a single sample)."""
    norm = (norm or "instance").lower()
    if norm == "batch":
        return nn.BatchNorm2d(num_features)
    if norm == "instance":
        return nn.InstanceNorm2d(num_features, affine=True)
    if norm == "none":
        return nn.Identity()
    raise ValueError(f"Unknown norm: {norm}")


class PatchDiscriminator(nn.Module):
    def __init__(self, in_channels: int = 6, use_spectral_norm: bool = False, norm: str = "instance"):
        """
        input concat(content, image) shape [B,6,H,W]
        norm: "instance" (default, stable at batch_size=1) / "batch" / "none"
        """
        super().__init__()

        def _maybe_sn(layer: nn.Module) -> nn.Module:
            if use_spectral_norm:
                return nn.utils.spectral_norm(layer)
            return layer

        def CBlock(in_c, out_c, use_norm=True):
            layers = [_maybe_sn(nn.Conv2d(in_c, out_c, 4, 2, 1))]
            if use_norm:
                layers.append(_make_norm(norm, out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        self.model = nn.Sequential(
            CBlock(in_channels, 64, use_norm=False),
            CBlock(64, 128),
            CBlock(128, 256),
            CBlock(256, 512),
            _maybe_sn(nn.Conv2d(512, 1, 4, 1, 1))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class MultiScalePatchDiscriminator(nn.Module):
    def __init__(self, in_channels: int = 6, num_scales: int = 2, use_spectral_norm: bool = False,
                 norm: str = "instance"):
        super().__init__()
        num_scales = max(1, int(num_scales))
        self.discriminators = nn.ModuleList([
            PatchDiscriminator(in_channels=in_channels, use_spectral_norm=use_spectral_norm, norm=norm)
            for _ in range(num_scales)
        ])
        self.downsample = nn.AvgPool2d(kernel_size=3, stride=2, padding=1, count_include_pad=False)

    def forward(self, x: torch.Tensor):
        preds = []
        feat = x
        for idx, disc in enumerate(self.discriminators):
            preds.append(disc(feat))
            if idx < len(self.discriminators) - 1:
                feat = self.downsample(feat)
        return preds


class LUTVolumeDiscriminator(nn.Module):
    """A spectral-normalized 3D critic for generated LUT volumes.

    Unlike the image PatchGAN, this critic sees the colour transform itself.
    It can therefore penalise implausible local behaviour even in colour bins
    that do not occur in a particular content image.
    """

    def __init__(self, base_channels: int = 32, use_spectral_norm: bool = True):
        super().__init__()

        def conv(in_channels: int, out_channels: int, stride: int = 2) -> nn.Module:
            layer = nn.Conv3d(in_channels, out_channels, kernel_size=4, stride=stride, padding=1)
            return nn.utils.spectral_norm(layer) if use_spectral_norm else layer

        self.model = nn.Sequential(
            conv(3, base_channels),
            nn.LeakyReLU(0.2, inplace=True),
            conv(base_channels, base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
            conv(base_channels * 2, base_channels * 4),
            nn.LeakyReLU(0.2, inplace=True),
            conv(base_channels * 4, 1, stride=1),
        )

    def forward(self, lut: torch.Tensor) -> torch.Tensor:
        # [B,R,G,B,3] -> [B,3,R,G,B] for Conv3d
        return self.model(lut.permute(0, 4, 1, 2, 3).contiguous())


class ConditionalLUTVolumeDiscriminator(nn.Module):
    """Projection discriminator for a ``(style embedding, 3D LUT)`` pair.

    A plain LUT critic can learn that a LUT looks real while ignoring whether it
    belongs to the reference image.  Projection conditioning makes the critic
    score the compatibility of the generated volume with the encoded style.
    """

    def __init__(self, latent_dim: int, base_channels: int = 32, use_spectral_norm: bool = True):
        super().__init__()

        def conv(in_channels: int, out_channels: int, stride: int = 2) -> nn.Module:
            layer = nn.Conv3d(in_channels, out_channels, kernel_size=4, stride=stride, padding=1)
            return nn.utils.spectral_norm(layer) if use_spectral_norm else layer

        self.features = nn.Sequential(
            conv(3, base_channels),
            nn.LeakyReLU(0.2, inplace=True),
            conv(base_channels, base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
            conv(base_channels * 2, base_channels * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool3d(1),
        )
        feature_dim = base_channels * 4
        self.unconditional = nn.Linear(feature_dim, 1)
        self.style_projection = nn.Linear(latent_dim, feature_dim, bias=False)

    def forward(self, lut: torch.Tensor, style_embedding: torch.Tensor) -> torch.Tensor:
        volume = lut.permute(0, 4, 1, 2, 3).contiguous()
        feature = self.features(volume).flatten(1)
        style_feature = self.style_projection(style_embedding)
        return self.unconditional(feature) + (feature * style_feature).sum(dim=1, keepdim=True)
