"""Train a reference-conditioned LUT GAN with scene-disjoint validation and test images."""
from pathlib import Path
import argparse
import json
import os
import random
import sys
import subprocess
from types import SimpleNamespace
import torch
from torch.utils.data import DataLoader
from PIL import Image, ImageOps
from torchvision.transforms.functional import to_tensor, to_pil_image
from modules import create_identity_lut, StyleEncoder, build_lut_generator
from dataset import MultiStyleLUTDataset
from adaptive import render
from train import unpack_batch
from lut_io import save_cube_lut

# Original, reproducible styles. These are not the presets in the historical experiment.
def bank():
    x=create_identity_lut(33)
    gray=x@torch.tensor([.2126,.7152,.0722])
    mono=gray[...,None]
    contrast=lambda v: (v-.5)*1.24+.5
    tables={
        'warm': x**torch.tensor([.74,1.06,1.44])*torch.tensor([1.04,1.,.93])+.025,
        'coast': x**torch.tensor([1.35,.91,.85])*torch.tensor([.88,1.02,.99])+.02,
        'silver': mono**1.15*torch.tensor([.94,.98,1.04])+.018,
        'amber': (.5*mono+.5*x)*torch.tensor([1.16,.89,.62])+.02,
        'matte': .17+.68*x,
        'night': x**1.32*torch.tensor([.52,.71,.94]),
        'punch': contrast(1.32*x-.32*mono),
        'highkey': .1+.92*x**.76,
        'rose': x**.93*torch.tensor([1.1,.81,.97])+.01,
        'olive': x**1.1*torch.tensor([1.,1.05,.64])+.01}
    return {k:v.clamp(0,1) for k,v in tables.items()}


def build(source, root):
    torch.set_num_threads(2)
    tables=bank()
    cubes=torch.stack(list(tables.values()))
    for key,t in tables.items():
        save_cube_lut(t,str(root/'cubes'/f'{key}.cube'))
    for i in range(280):
        path=f'{i:04d}.png'
        def read(expert):
            with Image.open(source/f'{i}{expert}.jpg') as im:
                return ImageOps.exif_transpose(im).convert("RGB").resize((128,128),Image.Resampling.BICUBIC)
        a,b=read('a'),read('c')
        if i<240:
            group='dev' if i<200 else 'test'
            dest=root/group/'content'
            dest.mkdir(parents=True,exist_ok=True)
            a.save(dest/path)
            target=root/group/'targets'
        else:
            target=root/('refs-train' if i<260 else 'refs-val' if i<270 else 'refs-test')
        x=to_tensor(a).unsqueeze(0).expand(len(tables),-1,-1,-1)
        views=render(x,cubes)
        for j,k in enumerate([*tables,'expert_c']):
            (target/k).mkdir(parents=True,exist_ok=True)
            (b if k=='expert_c' else to_pil_image(views[j])).save(target/k/path)
        if i%40==39:
            print('Prepared',i+1,'scenes',flush=True)


@torch.no_grad()
def test(root, out):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    pack=torch.load(out/'best.pth',map_location='cpu',weights_only=True)
    args=SimpleNamespace(**pack['args'])
    encoder=StyleEncoder(latent_dim=args.latent_dim,pretrained=False,arch=args.encoder_arch)
    encoder.load_state_dict(pack['encoder'])
    gen=build_lut_generator(args)
    gen.load_state_dict(pack['generator'])
    encoder.to(device).eval()
    gen.to(device).eval()
    data=MultiStyleLUTDataset(str(root/'test/content'),str(root/'refs-test'),
                              str(root/'test/targets'),image_size=128,style_norm=args.style_norm,
                              lut_root=str(root/'cubes'),lut_size=33)
    assert len(data)==440
    random.seed(121)
    grid=create_identity_lut(33,device=device)
    scores=[]
    for batch in DataLoader(data,batch_size=8):
        s,x,y,gt,mask=unpack_batch(batch,device)
        lut=gen(encoder(s),grid)
        pred=render(x,lut)
        for legacy in [False,True]:
            diff=(x if legacy else pred)-y
            metrics=torch.stack((diff.abs().mean((1,2,3)),diff.square().mean((1,2,3))),1)
            if legacy: base=metrics
            else: new=metrics
        scores.append(torch.column_stack([new,base,(lut-gt).abs().mean((1,2,3,4)),mask]).cpu())
    z=torch.cat(scores)
    def summary(t):
        return dict(n=len(t),image_mae=float(t[:,0].mean()),
                    psnr=float(-10*t[:,1].mean().log10()),
                    mean_psnr=float((-10*t[:,1].clamp_min(1e-12).log10()).mean()),
                    input_mae=float(t[:,2].mean()),input_psnr=float(-10*t[:,3].mean().log10()))
    known=z[z[:,5]>0]
    report=dict(epoch=pack['epoch'],all=summary(z),known=summary(known),
                expert_c=summary(z[z[:,5]==0]),lut_mae=float(known[:,4].mean()))
    (out/'test.json').write_text(json.dumps(report,indent=2))
    print('Test',report,flush=True)
    torch.save({k:pack[k] for k in ('encoder','generator','epoch','args')},out/'reference.pth')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pairs',type=Path)
    p.add_argument('--root',type=Path,default=Path('data/eleven'))
    p.add_argument('--out',type=Path,default=Path('outputs/reference'))
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--test-only',action='store_true')
    args=p.parse_args()
    d=args.root.resolve()
    if not args.test_only:
        if not (d/'ready').exists():
            build(args.pairs,d)
            (d/'ready').touch()
        if args.prepare_only: sys.exit(0)
        if not torch.cuda.is_available(): raise SystemExit('GPU required for the full training run')
        command=[sys.executable,'-u','train.py','--content_dir',d/'dev/content',
                 '--target_root',d/'dev/targets','--style_root',d/'refs-train',
                 '--val_style_root',d/'refs-val','--lut_root',d/'cubes','--save_dir',args.out]
        flags=('--generator_arch gan3d --encoder_arch resnet18 --pretrained_encoder '
               '--gan_base_channels 64 --delta_scale 1 --no_zero_mean --lut_size 33 '
               '--image_size 128 --augment --num_workers 2 --batch_size 12 --epochs 10 '
               '--num_scales 1 --lambda_rec 10 --lambda_lut 8 --lambda_adv 0.1 '
               '--lambda_lut_adv 0.02 --lut_disc_channels 16 --lambda_curve 0.3 '
               '--lambda_tv 0.05 --lambda_id 0.03 --encoder_lr 0.00002 --lr 0.0002 '
               '--seed 121 --val_ratio 0.1 --continue_run').split()
        subprocess.run(command+flags,check=True,cwd=Path(__file__).resolve().parent)
    test(d,args.out.resolve())
