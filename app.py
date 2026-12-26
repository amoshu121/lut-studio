import argparse
import os
import time
from types import SimpleNamespace
from typing import Optional, Tuple

import torch
from PIL import Image
from torchvision import transforms

import gradio as gr

from modules import StyleEncoder, build_lut_generator, create_identity_lut, apply_lut_3d


def parse_args():
    parser = argparse.ArgumentParser(description="LUT-GAN Gradio demo")
    parser.add_argument("--ckpt", type=str, required=True,
                        help="Path to checkpoint .pth")
    parser.add_argument("--image_size", type=int, default=256,
                        help="Style image resize for encoder (content keeps original size)")
    parser.add_argument("--device", type=str, default=None,
                        help="cuda or cpu; auto-detect if not set")
    parser.add_argument("--port", type=int, default=7860, help="Port for gradio; auto-fallback if busy")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host for gradio")
    return parser.parse_args()


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_style_transform(image_size: int, style_norm: str = "none"):
    # Must match how the encoder was trained: a pretrained (ImageNet) encoder expects
    # ImageNet-normalized input. Using the wrong normalization silently corrupts the
    # style latent and therefore the generated LUT.
    ops = [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ]
    if style_norm == "imagenet":
        ops.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(ops)


def _resolve_ckpt_path(raw_path: str) -> str:
    """
    Resolve a checkpoint path. Accepts:
    - direct file path
    - directory containing .pth files (picks latest by mtime)
    - basename of a .pth inside checkpoints/ (searches recursively)
    """
    if os.path.isfile(raw_path):
        return raw_path

    candidates = []
    if os.path.isdir(raw_path):
        search_roots = [raw_path]
    else:
        # look under checkpoints/ recursively for matching basename
        search_roots = [os.path.join("checkpoints")]
        target_name = os.path.basename(raw_path)
    for root in search_roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for fname in filenames:
                if not fname.endswith(".pth"):
                    continue
                if not os.path.isdir(raw_path):
                    if fname != target_name:
                        continue
                candidates.append(os.path.join(dirpath, fname))
    if not candidates:
        raise FileNotFoundError(f"Checkpoint not found: {raw_path}")
    # pick latest by modification time
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]


def load_models(ckpt_path: str, device: str) -> Tuple[StyleEncoder, torch.nn.Module, torch.Tensor, dict, str]:
    ckpt_path = _resolve_ckpt_path(ckpt_path)

    ckpt = torch.load(ckpt_path, map_location=device)
    ckpt_args = ckpt["args"]
    latent_dim = ckpt_args["latent_dim"]
    lut_size = ckpt_args["lut_size"]
    # Reconstruct the exact model the checkpoint was trained with. Defaults match the
    # original (older) behaviour so legacy checkpoints still load unchanged.
    encoder_arch = ckpt_args.get("encoder_arch", "resnet18")
    delta_scale = ckpt_args.get("delta_scale", 0.1)
    zero_mean = ckpt_args.get("zero_mean", True)
    gen_hidden = ckpt_args.get("gen_hidden", 512)
    gen_layers = ckpt_args.get("gen_layers", 1)
    learn_scale = ckpt_args.get("learn_scale", False)

    identity_lut = create_identity_lut(lut_size, device=device)
    # pretrained=False avoids network downloads; weights are loaded from the checkpoint
    encoder = StyleEncoder(latent_dim=latent_dim, pretrained=False, arch=encoder_arch)
    generator = build_lut_generator(SimpleNamespace(**ckpt_args))
    encoder.load_state_dict(ckpt["encoder"])
    generator.load_state_dict(ckpt["generator"])
    encoder.to(device).eval()
    generator.to(device).eval()
    return encoder, generator, identity_lut, ckpt_args, ckpt_path


from lut_io import save_cube_lut


def make_runner(encoder, generator, identity_lut, style_preprocess, content_preprocess, device, output_dir: str = "outputs"):
    os.makedirs(output_dir, exist_ok=True)
    to_pil = transforms.ToPILImage()

    def run(style_img: Optional[Image.Image], content_img: Optional[Image.Image], export_lut: bool):
        if style_img is None:
            return None, None, "请先上传风格图"
        try:
            style = style_preprocess(style_img).unsqueeze(0).to(device)
            with torch.no_grad():
                z = encoder(style)
                lut = generator(z, identity_lut)          # [1,N,N,N,3]
                out_pil = None
                if content_img is not None:
                    content = content_preprocess(content_img).unsqueeze(0).to(device)
                    out = apply_lut_3d(content, lut)      # [1,3,H,W]
                    out_pil = to_pil(out.squeeze(0).clamp(0, 1).cpu())
            lut_path = None
            if export_lut:
                stamp = int(time.time())
                lut_path = os.path.join(output_dir, f"style_{stamp}.cube")
                save_cube_lut(lut[0], lut_path)
            msg = "完成"
            if out_pil is None:
                msg = "已生成 LUT"
            if lut_path:
                msg += f" | LUT 已保存: {lut_path}"
            return out_pil, lut_path, msg
        except Exception as e:
            return None, None, f"出错: {e}"

    return run


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    # Content keeps original resolution; only normalize to tensor
    content_preprocess = transforms.ToTensor()
    encoder, generator, identity_lut, ckpt_args, resolved_ckpt = load_models(args.ckpt, device)
    # Build the style transform with the SAME normalization the checkpoint was trained with.
    style_norm = ckpt_args.get("style_norm", "none")
    style_preprocess = build_style_transform(args.image_size, style_norm)
    print(f"Loaded checkpoint from {resolved_ckpt} on {device} (style_norm={style_norm})")
    runner = make_runner(encoder, generator, identity_lut, style_preprocess, content_preprocess, device)

    with gr.Blocks(title="LUT-GAN Demo") as demo:
        gr.Markdown("## LUT-GAN: 从风格图生成 LUT 并应用到内容图（内容图可选，保持原图尺寸）")
        with gr.Row():
            style_in = gr.Image(type="pil", label="风格图")
            content_in = gr.Image(type="pil", label="内容图（可选，仅应用 LUT 时使用）")
        export_checkbox = gr.Checkbox(label="导出 LUT (.cube)", value=True)
        run_btn = gr.Button("生成 / 导出")
        out_img = gr.Image(type="pil", label="风格化结果")
        lut_file = gr.File(label="导出 LUT 文件")
        status = gr.Textbox(label="状态", interactive=False)
        reset_btn = gr.ClearButton([style_in, content_in, export_checkbox, out_img, lut_file, status])

        run_btn.click(fn=runner, inputs=[style_in, content_in, export_checkbox],
                      outputs=[out_img, lut_file, status])

    port = args.port
    last_err = None
    for _ in range(10):
        try:
            demo.launch(
                server_name=args.host,
                server_port=port,
                share=False,
                inbrowser=False,
                show_error=True,
            )
            return
        except OSError as e:
            last_err = e
            port += 1
            continue
    raise RuntimeError(f"Failed to launch Gradio after trying 10 ports starting at {args.port}") from last_err


if __name__ == "__main__":
    main()
