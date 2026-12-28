import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from modules.losses import curvature_loss, labeled_l1
from modules import (
    StyleEncoder,
    ConditionalLUTVolumeDiscriminator,
    MultiScalePatchDiscriminator,
    build_lut_generator,
    lut_tv_loss,
    lut_identity_loss,
    create_identity_lut,
    apply_lut_3d,
)
from dataset import PairedStyleDataset, MultiStyleLUTDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Train LUT-GAN on paired or multi-style datasets")
    parser.add_argument("--content_dir", type=str, required=True,
                        help="Path to content (original) images")
    parser.add_argument("--target_dir", type=str, default=None,
                        help="Path to target (styled) images for single-style training")
    parser.add_argument("--style_root", type=str, default=None,
                        help="Root folder with style reference images (multi-style)")
    parser.add_argument("--val_style_root", type=str, default=None,
                        help="Separate reference photos for validation, with the same style names")
    parser.add_argument("--target_root", type=str, default=None,
                        help="Root folder with target images (multi-style)")
    parser.add_argument("--lut_root", type=str, default=None,
                        help="Optional folder with LUT .cube files for LUT supervision")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--lut_size", type=int, default=33)
    parser.add_argument("--latent_dim", type=int, default=256)
    parser.add_argument("--encoder_arch", type=str, default="resnet18",
                        choices=["resnet18", "resnet50"],
                        help="Backbone for style encoder")
    parser.add_argument("--pretrained_encoder", action="store_true",
                        help="Use ImageNet pretrained weights for the style encoder")
    parser.add_argument("--style_norm", type=str, default="auto",
                        choices=["auto", "none", "imagenet"],
                        help="Normalization for style input; auto matches pretrained_encoder")
    parser.add_argument("--delta_scale", type=float, default=0.1,
                        help="Residual LUT scale (higher = stronger LUTs). Reference .cube LUTs "
                             "deviate from identity by ~0.25 mean / ~1.0 max, so use ~1.0.")
    parser.add_argument("--no_zero_mean", action="store_true",
                        help="Disable zero-mean residual in LUT generator")
    parser.add_argument("--learn_scale", action="store_true",
                        help="Make the LUT residual scale a learnable per-channel parameter")
    parser.add_argument("--generator_arch", choices=["direct", "basis", "gan3d"], default="direct",
                        help="direct = legacy MLP; basis = LUT-basis decoder; gan3d = volumetric GAN decoder")
    parser.add_argument("--num_lut_bases", type=int, default=16,
                        help="Number of learned 3D residual bases when --generator_arch basis")
    parser.add_argument("--gan_base_channels", type=int, default=128,
                        help="Initial 3D feature width for --generator_arch gan3d")
    parser.add_argument("--gen_hidden", type=int, default=512,
                        help="Hidden width of the LUT generator MLP")
    parser.add_argument("--gen_layers", type=int, default=1,
                        help="Number of hidden layers in the LUT generator MLP (1 = original)")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--encoder_lr", type=float, default=None,
                        help="Separate LR for the encoder (defaults to --lr). Use a smaller value "
                             "with --pretrained_encoder to preserve ImageNet features.")
    parser.add_argument("--lambda_rec", type=float, default=100.0)
    parser.add_argument("--lambda_adv", type=float, default=1.0)
    parser.add_argument("--lambda_curve", type=float, default=0.0,
                        help="Squared second differences on the RGB lattice")
    parser.add_argument("--clip_grad", type=float, default=1.0,
                        help="Maximum generator gradient norm (0 disables)")
    parser.add_argument("--lambda_tv", type=float, default=0.1)
    parser.add_argument("--lambda_id", type=float, default=0.2)
    parser.add_argument("--lambda_lut", type=float, default=1.0,
                        help="LUT supervision loss weight (requires lut_root)")
    parser.add_argument("--lambda_lut_adv", type=float, default=0.0,
                        help="Weight of the adversarial loss from the 3D LUT-volume critic")
    parser.add_argument("--lut_disc_channels", type=int, default=32,
                        help="Base channels of the 3D LUT-volume critic")
    parser.add_argument("--style_from_target", action="store_true",
                        help="Use target image as style input (multi-style)")
    parser.add_argument("--augment", action="store_true",
                        help="Enable geometric data augmentation (train split only)")
    parser.add_argument("--shadow_thresh", type=float, default=0.2,
                        help="Luminance threshold to upweight dark LUT bins")
    parser.add_argument("--shadow_boost", type=float, default=3.0,
                        help="Weight multiplier for bins darker than shadow_thresh")
    parser.add_argument("--num_scales", type=int, default=2,
                        help="Number of scales for multi-scale PatchGAN (>=1)")
    parser.add_argument("--disc_norm", type=str, default="instance",
                        choices=["instance", "batch", "none"],
                        help="Normalization in the discriminator (instance is safe at batch_size=1)")
    parser.add_argument("--val_ratio", type=float, default=0.1,
                        help="Fraction of content images held out for validation (0 disables)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=None,
                        help="Optional cap per epoch (for quick tests)")
    parser.add_argument("--progress_update", type=int, default=10,
                        help="Update progress postfix every N steps")
    parser.add_argument("--save_every", type=int, default=0,
                        help="Also save a per-epoch checkpoint every N epochs (0 = only best/last)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Optional checkpoint to warm-start encoder/generator")
    parser.add_argument("--continue_run", action="store_true",
                        help="Restore the last complete epoch including optimizer and RNG state")
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def resolve_style_norm(args) -> str:
    if args.style_norm == "auto":
        return "imagenet" if args.pretrained_encoder else "none"
    return args.style_norm


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def split_train_val(dataset, val_ratio: float, seed: int):
    """Split sample indices into train/val grouped by content filename, so a content
    image never appears in both splits. Returns (train_indices, val_indices)."""
    if val_ratio <= 0:
        return list(range(len(dataset))), []
    by_content = {}
    for idx in range(len(dataset)):
        key = os.path.basename(dataset.content_path(idx))
        by_content.setdefault(key, []).append(idx)

    keys = sorted(by_content.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)
    n_val = max(1, int(round(len(keys) * val_ratio)))
    val_keys = set(keys[:n_val])

    train_idx, val_idx = [], []
    for key, idxs in by_content.items():
        (val_idx if key in val_keys else train_idx).extend(idxs)
    return sorted(train_idx), sorted(val_idx)


def unpack_batch(batch, device):
    if len(batch) == 3:
        style_img, content_img, target_img = batch
        lut_gt, lut_mask = None, None
    else:
        style_img, content_img, target_img, lut_gt, lut_mask = batch
        lut_gt = lut_gt.to(device)
        lut_mask = lut_mask.to(device)
    return (style_img.to(device), content_img.to(device), target_img.to(device), lut_gt, lut_mask)


@torch.no_grad()
def evaluate(encoder, generator, loader, identity_lut, device):
    """Validation metrics: image L1 / PSNR, and LUT L1 where a GT LUT is available."""
    encoder.eval()
    generator.eval()
    tot_l1, tot_mse, n = 0.0, 0.0, 0
    tot_lut, n_lut = 0.0, 0
    for batch in loader:
        style_img, content_img, target_img, lut_gt, lut_mask = unpack_batch(batch, device)
        B = style_img.size(0)
        z = encoder(style_img)
        lut = generator(z, identity_lut)
        fake = apply_lut_3d(content_img, lut)

        tot_l1 += (fake - target_img).abs().mean().item() * B
        tot_mse += ((fake - target_img) ** 2).mean().item() * B
        n += B

        if lut_gt is not None and lut_mask is not None:
            per = (lut - lut_gt).abs().mean(dim=(1, 2, 3, 4))  # [B]
            sel = lut_mask.view(B) > 0
            if sel.any():
                tot_lut += per[sel].sum().item()
                n_lut += int(sel.sum().item())

    img_l1 = tot_l1 / max(1, n)
    mse = tot_mse / max(1, n)
    psnr = float("inf") if mse <= 0 else 10.0 * math.log10(1.0 / mse)
    lut_l1 = (tot_lut / n_lut) if n_lut else None
    return {"img_l1": img_l1, "psnr": psnr, "lut_l1": lut_l1}


def main():
    args = parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.save_dir, exist_ok=True)
    style_norm = resolve_style_norm(args)

    # Dataset & loader. Build two views over the same files: one (train) with augmentation,
    # one (val) without, so validation metrics stay clean and comparable.
    def build_dataset(augment: bool, validation=False):
        if args.style_root or args.target_root:
            if not args.style_root or not args.target_root:
                raise ValueError("Both --style_root and --target_root are required for multi-style training")
            return MultiStyleLUTDataset(
                content_dir=args.content_dir,
                style_root=(args.val_style_root or args.style_root) if validation else args.style_root,
                target_root=args.target_root,
                image_size=args.image_size,
                style_norm=style_norm,
                lut_root=args.lut_root,
                lut_size=args.lut_size,
                use_target_as_style=args.style_from_target,
                augment=augment,
            )
        if not args.target_dir:
            raise ValueError("--target_dir is required for single-style training")
        return PairedStyleDataset(
            content_dir=args.content_dir,
            target_dir=args.target_dir,
            image_size=args.image_size,
            style_norm=style_norm,
            use_target_as_style=True,
            augment=augment,
        )

    train_base = build_dataset(augment=args.augment)
    train_idx, val_idx = split_train_val(train_base, args.val_ratio, args.seed)
    train_set = Subset(train_base, train_idx)

    val_loader = None
    if val_idx:
        val_base = build_dataset(augment=False, validation=True)
        if args.val_style_root and [(k,p) for k,p,_ in val_base.samples] != [(k,p) for k,p,_ in train_base.samples]:
            raise ValueError("Validation references must cover the same styles as training")
        val_set = Subset(val_base, val_idx)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=device.startswith("cuda"))

    dataloader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.startswith("cuda"),
    )
    print(f"Num pairs: {len(train_base)} (train {len(train_idx)}, val {len(val_idx)})")

    # Identity LUT
    identity_lut = create_identity_lut(args.lut_size, device=device)  # [N,N,N,3]

    # Models
    encoder = StyleEncoder(
        latent_dim=args.latent_dim,
        pretrained=args.pretrained_encoder,
        arch=args.encoder_arch,
    ).to(device)
    generator = build_lut_generator(args).to(device)
    discriminator = None
    if args.lambda_adv > 0:
        discriminator = MultiScalePatchDiscriminator(
            in_channels=6,
            num_scales=max(1, args.num_scales),
            use_spectral_norm=True,
            norm=args.disc_norm,
        ).to(device)
    lut_discriminator = None
    if args.lambda_lut_adv > 0:
        if not args.lut_root:
            raise ValueError("--lambda_lut_adv requires --lut_root with real LUT volumes")
        lut_discriminator = ConditionalLUTVolumeDiscriminator(
            latent_dim=args.latent_dim,
            base_channels=args.lut_disc_channels,
        ).to(device)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        encoder.load_state_dict(ckpt["encoder"])
        generator.load_state_dict(ckpt["generator"])
        if discriminator is not None:
            disc_state = ckpt.get("discriminator")
            if isinstance(disc_state, dict):
                try:
                    discriminator.load_state_dict(disc_state)
                except RuntimeError as exc:
                    print(f"[resume] discriminator not loaded ({exc}); starting D from scratch")
        if lut_discriminator is not None:
            lut_disc_state = ckpt.get("lut_discriminator")
            if isinstance(lut_disc_state, dict):
                try:
                    lut_discriminator.load_state_dict(lut_disc_state)
                except RuntimeError as exc:
                    print(f"[resume] LUT discriminator not loaded ({exc}); starting LUT D from scratch")
        print(f"Loaded weights from {args.resume}")

    encoder_lr = args.encoder_lr if args.encoder_lr is not None else args.lr
    optimizer_G = torch.optim.Adam(
        [
            {"params": encoder.parameters(), "lr": encoder_lr},
            {"params": generator.parameters(), "lr": args.lr},
        ],
        betas=(0.5, 0.999),
    )
    optimizer_D = None
    if discriminator is not None:
        optimizer_D = torch.optim.Adam(
            discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999)
        )
    optimizer_lut_D = None
    if lut_discriminator is not None:
        optimizer_lut_D = torch.optim.Adam(lut_discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))

    scheduler_G = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_G, T_max=max(1, args.epochs))
    scheduler_D = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_D, T_max=max(1, args.epochs))
                   if optimizer_D is not None else None)
    scheduler_lut_D = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_lut_D, T_max=max(1, args.epochs))
                       if optimizer_lut_D is not None else None)

    criterion_l1 = nn.L1Loss()

    style_norm_resolved = style_norm

    optim = [opt for opt in [optimizer_G, optimizer_D, optimizer_lut_D] if opt is not None]
    sched = [s for s in [scheduler_G, scheduler_D, scheduler_lut_D] if s is not None]
    def save_ckpt(path, epoch, full=False):
        ckpt_args = dict(vars(args))
        ckpt_args["style_norm"] = style_norm_resolved
        ckpt_args["zero_mean"] = not args.no_zero_mean
        state = {
            "encoder": encoder.state_dict(),
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict() if discriminator is not None else None,
            "lut_discriminator": lut_discriminator.state_dict() if lut_discriminator is not None else None,
            "epoch": epoch,
            "args": ckpt_args,
        }
        if full:
            state.update(optim=[o.state_dict() for o in optim], sched=[s.state_dict() for s in sched],
                         rng=random.getstate(), cpu=torch.get_rng_state(), best_score=best_score,
                         cuda=torch.cuda.get_rng_state_all() if device.startswith('cuda') else [],
                         history=history)
        torch.save(state, path + ".partial")
        os.replace(path + ".partial", path)

    steps_per_epoch = len(dataloader)
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)
    total_steps = steps_per_epoch * args.epochs
    progress_interval = max(1, args.progress_update)
    progress = tqdm(total=total_steps, desc="Training", dynamic_ncols=True, file=sys.stdout)
    start_time = time.time()
    best_score = float("inf")
    best_path = os.path.join(args.save_dir, "best.pth")
    last_path = os.path.join(args.save_dir, "last.pth")

    history = []
    first = 0
    if args.continue_run and os.path.isfile(last_path):
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        for field in ("epochs", "batch_size", "seed", "lut_size", "generator_arch", "image_size", "val_ratio"):
            if state["args"][field] != getattr(args, field):
                raise ValueError(f"Cannot change {field} when continuing a run")
        for key, module in (("encoder",encoder),("generator",generator),("discriminator",discriminator),
                            ("lut_discriminator",lut_discriminator)):
            if module is not None:
                module.load_state_dict(state[key])
        for obj, prev in zip(optim+sched, state["optim"]+state["sched"], strict=True):
            obj.load_state_dict(prev)
        first, best_score, history = state["epoch"], state["best_score"], state["history"]
        random.setstate(state["rng"])
        torch.set_rng_state(state["cpu"])
        if device.startswith("cuda"):
            torch.cuda.set_rng_state_all(state["cuda"])
        progress.update(first*steps_per_epoch)
        del state
    for epoch in range(first, args.epochs):
        encoder.train()
        generator.train()
        if discriminator is not None:
            discriminator.train()
        if lut_discriminator is not None:
            lut_discriminator.train()

        running_G, running_D, running_lut_D = 0.0, 0.0, 0.0
        lut_disc_steps = 0
        step_count = 0
        epoch_start = time.time()

        for batch in dataloader:
            step_count += 1
            style_img, content_img, target_img, lut_gt, lut_mask = unpack_batch(batch, device)
            B = style_img.size(0)

            # ----- 1. Generator forward -----
            z = encoder(style_img)                               # [B,latent_dim]
            lut = generator(z, identity_lut)                     # [B,N,N,N,3]
            fake_img = apply_lut_3d(content_img, lut)            # [B,3,H,W]

            # ----- 2. Train discriminator D -----
            loss_D = torch.tensor(0.0, device=device)
            if discriminator is not None and optimizer_D is not None:
                optimizer_D.zero_grad()

                real_pair = torch.cat([content_img, target_img], dim=1)   # [B,6,H,W]
                fake_pair = torch.cat([content_img, fake_img.detach()], dim=1)

                pred_real_list = discriminator(real_pair)
                pred_fake_list = discriminator(fake_pair)

                # LSGAN loss averaged across scales
                loss_D_real = sum(((pred_real - 1) ** 2).mean() for pred_real in pred_real_list) / len(pred_real_list)
                loss_D_fake = sum((pred_fake ** 2).mean() for pred_fake in pred_fake_list) / len(pred_fake_list)
                loss_D = 0.5 * (loss_D_real + loss_D_fake)

                loss_D.backward()
                optimizer_D.step()

            # ----- 2b. Train a critic directly on the LUT volume -----
            loss_lut_D = torch.tensor(0.0, device=device)
            if lut_discriminator is not None and optimizer_lut_D is not None:
                # A batch may contain styles without a matching source LUT.  Do
                # not invent a "real" volume for those entries.
                if lut_gt is None or lut_mask is None:
                    raise RuntimeError("LUT critic enabled but the batch has no ground-truth LUT")
                selected = lut_mask.view(B) > 0
                if selected.any():
                    optimizer_lut_D.zero_grad()
                    style_condition = z.detach()[selected]
                    pred_real_lut = lut_discriminator(lut_gt[selected], style_condition)
                    pred_fake_lut = lut_discriminator(lut.detach()[selected], style_condition)
                    loss_lut_D = 0.5 * (((pred_real_lut - 1) ** 2).mean() + (pred_fake_lut ** 2).mean())
                    loss_lut_D.backward()
                    optimizer_lut_D.step()
                    lut_disc_steps += 1

            # ----- 3. Train generator G -----
            optimizer_G.zero_grad()

            loss_G_adv = torch.tensor(0.0, device=device)
            if discriminator is not None:
                fake_pair_for_G = torch.cat([content_img, fake_img], dim=1)
                pred_fake_for_G_list = discriminator(fake_pair_for_G)
                loss_G_adv = sum(((pred_fake_for_G - 1) ** 2).mean() for pred_fake_for_G in pred_fake_for_G_list) / len(pred_fake_for_G_list)
            loss_G_lut_adv = torch.tensor(0.0, device=device)
            if lut_discriminator is not None and lut_mask is not None:
                selected = lut_mask.view(B) > 0
                if selected.any():
                    pred_fake_lut_for_G = lut_discriminator(lut[selected], z.detach()[selected])
                    loss_G_lut_adv = ((pred_fake_lut_for_G - 1) ** 2).mean()
            loss_G_rec = criterion_l1(fake_img, target_img)
            loss_G_tv = lut_tv_loss(lut)
            loss_G_id = lut_identity_loss(
                lut,
                identity_lut,
                shadow_thresh=args.shadow_thresh,
                shadow_boost=args.shadow_boost,
            )

            loss_G_lut = torch.tensor(0.0, device=device)
            if lut_gt is not None and lut_mask is not None and args.lambda_lut > 0:
                loss_G_lut = labeled_l1(lut, lut_gt, lut_mask)

            loss_G = (args.lambda_adv * loss_G_adv +
                      args.lambda_rec * loss_G_rec +
                      args.lambda_tv * loss_G_tv +
                      args.lambda_id * loss_G_id +
                      args.lambda_lut * loss_G_lut +
                      args.lambda_lut_adv * loss_G_lut_adv)

            if args.lambda_curve:
                loss_G = loss_G + args.lambda_curve * curvature_loss(lut)
            loss_G.backward()
            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for group in optimizer_G.param_groups for p in group["params"]], args.clip_grad)
            optimizer_G.step()

            running_G += loss_G.item()
            running_D += loss_D.item()
            running_lut_D += loss_lut_D.item()

            progress.update(1)
            if (progress.n % progress_interval == 0) or (progress.n == total_steps):
                elapsed = time.time() - start_time
                eta = (elapsed / progress.n) * (total_steps - progress.n) if progress.n else 0.0
                progress.set_postfix({
                    "epoch": f"{epoch+1}/{args.epochs}",
                    "G": f"{loss_G.item():.3f}",
                    "D": f"{loss_D.item():.3f}",
                    "LUT_D": f"{loss_lut_D.item():.3f}",
                    "eta": format_duration(eta),
                })

            if args.max_steps and step_count >= args.max_steps:
                break

        scheduler_G.step()
        if scheduler_D is not None:
            scheduler_D.step()
        if scheduler_lut_D is not None and lut_disc_steps > 0:
            scheduler_lut_D.step()

        denom = max(1, step_count)
        avg_G = running_G / denom
        avg_D = running_D / denom
        avg_lut_D = running_lut_D / denom
        elapsed_epoch = time.time() - epoch_start

        # ----- Validation & checkpoint selection -----
        val_str = ""
        if val_loader is not None:
            rng = random.getstate()
            random.seed(args.seed)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(args.seed)
                metrics = evaluate(encoder, generator, val_loader, identity_lut, device)
            random.setstate(rng)
            score = metrics["lut_l1"] if metrics["lut_l1"] is not None else metrics["img_l1"]
            lut_part = f", val_lutL1={metrics['lut_l1']:.4f}" if metrics["lut_l1"] is not None else ""
            val_str = f" | val_imgL1={metrics['img_l1']:.4f}, val_PSNR={metrics['psnr']:.2f}dB{lut_part}"
        else:
            score = avg_G  # no held-out data: fall back to training loss

        print(
            f"[Epoch {epoch+1}/{args.epochs}] G_loss={avg_G:.4f}, D_loss={avg_D:.4f}, LUT_D_loss={avg_lut_D:.4f} "
            f"| epoch_time={format_duration(elapsed_epoch)}{val_str}"
        )

        history.append(dict(epoch=epoch+1, generator=avg_G, discriminator=avg_D,
                            validation=metrics if val_loader is not None else None))
        if score < best_score:
            best_score = score
            save_ckpt(best_path, epoch + 1)
            print(f"  -> new best (score={best_score:.4f}); saved {best_path}")
        save_ckpt(last_path, epoch + 1, full=True)
        with open(os.path.join(args.save_dir, 'history.json'), 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2)
        if args.save_every and (epoch + 1) % args.save_every == 0:
            save_ckpt(os.path.join(args.save_dir, f"lutgan_epoch_{epoch+1}.pth"), epoch + 1)

    progress.close()
    print(f"Done. Best score={best_score:.4f}. best={best_path}, last={last_path}")


if __name__ == "__main__":
    main()
