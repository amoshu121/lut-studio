"""Compare global LUTs on a new, common FiveK Expert A to C test partition."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json

import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import to_tensor
from adaptive import AdaptiveLUT, render, read
from modules import StyleEncoder, build_lut_generator, create_identity_lut
from preprocess import build_style_transform


def rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert('RGB').resize((128,128), Image.Resampling.BICUBIC)


def measure(diff):
    mse = diff.square().mean(dim=(-3,-2,-1)).clamp_min(1e-12)
    return dict(image_mae=diff.abs().mean().item(), psnr=(-10*mse.mean().log10()).item(),
                mean_psnr=(-10*mse.log10()).mean().item())


@torch.no_grad()
def compare(pairs, checkpoint, baseline):
    torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    pack=torch.load(checkpoint, map_location='cpu', weights_only=True)
    args=SimpleNamespace(**pack['args'])
    encoder=StyleEncoder(latent_dim=args.latent_dim, pretrained=False, arch=args.encoder_arch)
    encoder.load_state_dict(pack['encoder'])
    decoder=build_lut_generator(args)
    decoder.load_state_dict(pack['generator'])
    encoder.to(device).eval()
    decoder.to(device).eval()
    tf=build_style_transform(128, args.style_norm)
    refs=torch.stack([tf(rgb(pairs/f'{i}c.jpg')) for i in range(4350,4360)]).to(device)
    tables=decoder(encoder(refs),create_identity_lut(33,device=device))
    adaptive=AdaptiveLUT()
    adaptive.load_state_dict(torch.load(baseline, map_location='cpu', weights_only=True))
    adaptive.to(device).eval()
    scenes=range(4200,4350)
    x,y=(torch.stack([to_tensor(rgb(pairs/f'{i}{c}.jpg')) for i in scenes]).to(device)
         for c in 'ac')
    small=torch.stack([read(pairs/f'{i}a.jpg') for i in scenes]).to(device)
    # Evaluate every reference on every scene. No oracle best-reference selection.
    predictions=torch.stack([render(x,t.expand(len(x),-1,-1,-1,-1)) for t in tables])
    avg=predictions.mean(0)
    auto=render(x,adaptive(small))
    return dict(epoch=pack['epoch'], scenes=len(x), references=len(tables), input=measure(x-y),
                single_reference=measure(predictions-y[None]), mean_table=measure(avg-y),
                adaptive=measure(auto-y))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pairs',type=Path)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--baseline',type=Path,default=Path('weights/adaptive.pt'))
    p.add_argument('--out',type=Path,default=Path('weights/expert.json'))
    args=p.parse_args()
    result=compare(args.pairs,args.checkpoint,args.baseline)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n',newline='\n')
    print(json.dumps(result),flush=True)
