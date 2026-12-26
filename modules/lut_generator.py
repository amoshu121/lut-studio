import torch
import torch.nn as nn


class LUTGenerator(nn.Module):
    def __init__(
        self,
        latent_dim: int = 256,
        size: int = 17,
        delta_scale: float = 0.1,
        zero_mean: bool = True,
        hidden_dim: int = 512,
        n_hidden: int = 1,
        learn_scale: bool = False,
    ):
        """
        latent_dim: style latent size
        size:       LUT grid size N (output is [B,N,N,N,3])
        delta_scale: max magnitude of the residual added to the identity LUT.
                     The real reference .cube LUTs deviate from identity by ~0.25 on
                     average and up to ~1.0, so a too-small value (e.g. 0.1/0.2) makes
                     strong looks unreachable. Train with ~1.0 to cover them.
        zero_mean:  subtract the residual mean to avoid global brightness shifts
                    (keep this OFF for film looks that legitimately shift exposure).
        hidden_dim: width of the MLP hidden layers.
        n_hidden:   number of hidden layers. n_hidden=1 reproduces the original
                    single-hidden-layer architecture so old checkpoints still load.
        learn_scale: if True, the residual scale is a learnable per-channel parameter
                    initialised to delta_scale (adds `log_scale` to the state dict).
        """
        super().__init__()
        self.size = size
        self.delta_scale = delta_scale
        self.zero_mean = zero_mean
        self.learn_scale = learn_scale

        out_dim = size * size * size * 3
        layers = [nn.Linear(latent_dim, hidden_dim), nn.ReLU(inplace=True)]
        for _ in range(max(1, n_hidden) - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True)]
        layers.append(nn.Linear(hidden_dim, out_dim))
        # n_hidden=1 -> [Linear, ReLU, Linear], identical to the original module so
        # pre-existing checkpoints (fc.0.*, fc.2.*) load without remapping.
        self.fc = nn.Sequential(*layers)

        if learn_scale:
            # Parameterise scale in log-space (per RGB channel) so it stays positive.
            self.log_scale = nn.Parameter(torch.full((3,), float(torch.log(torch.tensor(delta_scale)))))

    def _scale(self):
        if self.learn_scale:
            return self.log_scale.exp().view(1, 1, 1, 1, 3)
        return self.delta_scale

    def forward(self, z, identity_lut: torch.Tensor):
        """
        z: [B,latent_dim]
        identity_lut: [N,N,N,3]
        return: [B,N,N,N,3]
        """
        B = z.size(0)
        N = self.size
        delta = self.fc(z)                      # [B,N^3*3]
        delta = delta.view(B, N, N, N, 3)
        delta = torch.tanh(delta) * self._scale()  # limit residual magnitude
        if self.zero_mean:
            # Zero-mean the residual to avoid global brightness shifts
            delta = delta - delta.mean(dim=(1, 2, 3, 4), keepdim=True)

        lut = identity_lut.unsqueeze(0) + delta
        lut = torch.clamp(lut, 0, 1)
        # Anchor extreme corners so black/white remain stable
        lut[:, 0, 0, 0, :] = 0.0
        lut[:, -1, -1, -1, :] = 1.0
        return lut


class BasisLUTGenerator(nn.Module):
    """Style-conditioned generator built from a compact bank of 3D LUT bases.

    A direct MLP has to predict ``N^3 * 3`` unrelated values for every style.
    This generator instead learns a small set of residual colour transforms and
    predicts their mixture weights from the reference-image embedding.  The
    resulting inductive bias is useful for LUTs: the same colour behaviour is
    shared across styles, and a produced LUT can be inspected as a combination
    of learned bases rather than as an opaque 100k-value vector.

    The public ``forward(z, identity_lut)`` signature deliberately matches
    :class:`LUTGenerator`, so inference/export code can use either model.
    """

    def __init__(
        self,
        latent_dim: int = 256,
        size: int = 33,
        delta_scale: float = 1.0,
        zero_mean: bool = False,
        num_bases: int = 16,
        hidden_dim: int = 256,
    ):
        super().__init__()
        if num_bases < 1:
            raise ValueError("num_bases must be positive")
        self.size = size
        self.delta_scale = delta_scale
        self.zero_mean = zero_mean
        self.num_bases = num_bases

        # Small init makes the initial transform close to identity.  The basis
        # dimensions are [K, R, G, B, channel].
        self.bases = nn.Parameter(torch.empty(num_bases, size, size, size, 3))
        nn.init.normal_(self.bases, mean=0.0, std=0.01)
        self.coefficients = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_bases),
        )

    def forward(self, z: torch.Tensor, identity_lut: torch.Tensor) -> torch.Tensor:
        weights = torch.tanh(self.coefficients(z)) / float(self.num_bases)  # [B,K]
        delta = torch.einsum("bk,kxyzq->bxyzq", weights, self.bases)
        delta = torch.tanh(delta) * self.delta_scale
        if self.zero_mean:
            delta = delta - delta.mean(dim=(1, 2, 3, 4), keepdim=True)

        lut = torch.clamp(identity_lut.unsqueeze(0) + delta, 0.0, 1.0)
        lut[:, 0, 0, 0, :] = 0.0
        lut[:, -1, -1, -1, :] = 1.0
        return lut


class GAN3DLUTGenerator(nn.Module):
    """A conditional 3D convolutional GAN generator for LUT volumes.

    The style embedding is projected only once into a 3x3x3 feature volume;
    successive ``ConvTranspose3d`` blocks then *generate* the complete LUT in
    RGB colour space.  Thus the LUT decoder is a volumetric GAN, rather than a
    dense MLP that directly regresses all ``N^3 * 3`` entries.

    Supported grid sizes follow ``3 -> 5 -> 9 -> 17 -> 33``.  This covers the
    17/33 grids used by this project and keeps the generator fully convolutional
    after the initial conditional projection.
    """

    def __init__(
        self,
        latent_dim: int = 256,
        size: int = 33,
        delta_scale: float = 1.0,
        zero_mean: bool = False,
        base_channels: int = 128,
    ):
        super().__init__()
        valid_sizes = {3, 5, 9, 17, 33}
        if size not in valid_sizes:
            raise ValueError(f"GAN3DLUTGenerator supports {sorted(valid_sizes)}, got {size}")
        self.size = size
        self.delta_scale = delta_scale
        self.zero_mean = zero_mean
        self.base_channels = base_channels
        self.seed = nn.Linear(latent_dim, base_channels * 3 * 3 * 3)

        blocks = []
        channels = base_channels
        spatial = 3
        while spatial < size:
            out_channels = max(32, channels // 2)
            blocks.extend([
                nn.ConvTranspose3d(channels, out_channels, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(num_groups=min(8, out_channels), num_channels=out_channels),
                nn.LeakyReLU(0.2, inplace=True),
            ])
            channels = out_channels
            spatial = spatial * 2 - 1
        self.decoder = nn.Sequential(*blocks)
        self.to_delta = nn.Conv3d(channels, 3, kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor, identity_lut: torch.Tensor) -> torch.Tensor:
        batch = z.shape[0]
        feature = self.seed(z).view(batch, self.base_channels, 3, 3, 3)
        delta = self.to_delta(self.decoder(feature)).permute(0, 2, 3, 4, 1).contiguous()
        delta = torch.tanh(delta) * self.delta_scale
        if self.zero_mean:
            delta = delta - delta.mean(dim=(1, 2, 3, 4), keepdim=True)

        lut = torch.clamp(identity_lut.unsqueeze(0) + delta, 0.0, 1.0)
        lut[:, 0, 0, 0, :] = 0.0
        lut[:, -1, -1, -1, :] = 1.0
        return lut
