import random

from torchvision import transforms
from torchvision.transforms import functional as TF

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def paired_geometric_aug(img_a, img_b, image_size: int):
    """Apply the SAME random geometric transform (hflip + resized crop) to a content/
    target pair so their pixel correspondence is preserved. Returns two PIL images.
    Color is left untouched on purpose — jittering color would change the look itself."""
    if random.random() < 0.5:
        img_a = TF.hflip(img_a)
        img_b = TF.hflip(img_b)
    i, j, h, w = transforms.RandomResizedCrop.get_params(img_a, scale=(0.7, 1.0), ratio=(0.9, 1.1))
    img_a = TF.resized_crop(img_a, i, j, h, w, (image_size, image_size))
    img_b = TF.resized_crop(img_b, i, j, h, w, (image_size, image_size))
    return img_a, img_b


def style_geometric_aug(img, image_size: int):
    """Independent geometric augmentation for the style input, so the encoder becomes
    robust to framing/zoom while the underlying color statistics are preserved."""
    if random.random() < 0.5:
        img = TF.hflip(img)
    i, j, h, w = transforms.RandomResizedCrop.get_params(img, scale=(0.7, 1.0), ratio=(0.9, 1.1))
    img = TF.resized_crop(img, i, j, h, w, (image_size, image_size))
    return img


def normalize_style_norm(style_norm: str) -> str:
    if not style_norm:
        return "none"
    style_norm = style_norm.lower()
    if style_norm not in ("none", "imagenet"):
        raise ValueError(f"Unsupported style_norm: {style_norm}")
    return style_norm


def build_style_transform(image_size: int, style_norm: str = "none") -> transforms.Compose:
    style_norm = normalize_style_norm(style_norm)
    tfms = [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ]
    if style_norm == "imagenet":
        tfms.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return transforms.Compose(tfms)


def build_image_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])
