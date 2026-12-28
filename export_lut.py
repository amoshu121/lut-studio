import argparse
from types import SimpleNamespace

import torch
from PIL import Image, ImageOps

from modules import (
    StyleEncoder,
    build_lut_generator,
    create_identity_lut,
)
from preprocess import build_style_transform


def parse_args():
    p = argparse.ArgumentParser(description="Export 3D LUT (.cube) from a style image")
    p.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint .pth")
    p.add_argument("--style", nargs="+", required=True, help="One or more photos with a consistent grade")
    p.add_argument("--lut_path", type=str, required=True, help="Output .cube path")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--image_size", type=int, help="Override the checkpoint image size")
    return p.parse_args()


def load_style(path, size, style_norm):
    tfm = build_style_transform(size, style_norm)
    with Image.open(path) as src:
        img = ImageOps.exif_transpose(src).convert("RGB").resize((size,size), Image.Resampling.BICUBIC)
        return tfm(img).unsqueeze(0)


from lut_io import save_cube_lut


@torch.inference_mode()
def mean_table(encoder, generator, identity, photos):
    """Predict one photo at a time to bound memory use on small GPUs."""
    result = torch.zeros_like(identity)
    count = 0
    for photo in photos:
        result.add_(generator(encoder(photo.to(identity.device)), identity)[0])
        count += 1
    if not count:
        raise ValueError("Provide at least one reference photo")
    return result / count


def main():
    args = parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    ckpt_args = ckpt["args"]
    lut_size = ckpt_args["lut_size"]
    latent_dim = ckpt_args["latent_dim"]
    encoder_arch = ckpt_args.get("encoder_arch", "resnet18")
    style_norm = ckpt_args.get("style_norm", "none")

    identity_lut = create_identity_lut(lut_size, device=device)

    encoder = StyleEncoder(latent_dim=latent_dim, arch=encoder_arch, pretrained=False)
    generator = build_lut_generator(SimpleNamespace(**ckpt_args))

    encoder.load_state_dict(ckpt["encoder"])
    generator.load_state_dict(ckpt["generator"])

    encoder.to(device).eval()
    generator.to(device).eval()

    size = args.image_size or ckpt_args.get("image_size", 256)
    photos = (load_style(path, size, style_norm) for path in args.style)
    lut = mean_table(encoder, generator, identity_lut, photos)
    save_cube_lut(lut, args.lut_path)


if __name__ == "__main__":
    main()
