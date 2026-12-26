"""Model construction shared by training, CLI tools, and the demo.

Keeping this in one place prevents a new checkpoint architecture from loading
in training but silently failing in export or the Gradio demo.
"""

from .lut_generator import BasisLUTGenerator, GAN3DLUTGenerator, LUTGenerator


def build_lut_generator(args):
    """Build a generator from argparse/checkpoint arguments.

    Missing fields intentionally select the original direct generator so all
    pre-v3 checkpoints remain loadable.
    """
    arch = getattr(args, "generator_arch", "direct")
    common = dict(
        latent_dim=getattr(args, "latent_dim", 256),
        size=getattr(args, "lut_size", 33),
        delta_scale=getattr(args, "delta_scale", 0.1),
        zero_mean=getattr(args, "zero_mean", not getattr(args, "no_zero_mean", False)),
    )
    if arch == "basis":
        return BasisLUTGenerator(
            **common,
            num_bases=getattr(args, "num_lut_bases", 16),
            hidden_dim=getattr(args, "gen_hidden", 256),
        )
    if arch == "gan3d":
        return GAN3DLUTGenerator(
            **common,
            base_channels=getattr(args, "gan_base_channels", 128),
        )
    if arch != "direct":
        raise ValueError(f"Unknown generator architecture: {arch}")
    return LUTGenerator(
        **common,
        hidden_dim=getattr(args, "gen_hidden", 512),
        n_hidden=getattr(args, "gen_layers", 1),
        learn_scale=getattr(args, "learn_scale", False),
    )
