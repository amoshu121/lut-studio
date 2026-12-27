"""Input-conditioned neural LUTs trained on aligned FiveK expert renditions."""
import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image, ImageOps
from torchvision.transforms.functional import to_tensor

from modules import BasisLUTGenerator, create_identity_lut
from modules.losses import curvature_loss
from lut_io import save_cube_lut


class AdaptiveLUT(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 12, 5, 2, 2), nn.SiLU(),
            nn.Conv2d(12, 24, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(24, 32, 3, 2, 1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.decoder = BasisLUTGenerator(latent_dim=44, size=9, delta_scale=1.,
                                         num_bases=8, hidden_dim=64)
        self.register_buffer("grid", create_identity_lut(9))

    def forward(self, x):
        scaled = (x - .5) * 2
        stats = torch.cat([v.mean((2, 3)) for v in
                           (scaled, scaled.square(), (scaled - .6).relu(), (-scaled - .6).relu())], 1)
        return self.decoder(torch.cat([self.encoder(scaled), stats], 1), self.grid)


def render(x, lut):
    # grid_sample addresses the final spatial axis first. The LUT stores R,G,B.
    grid = (2*x.flip(1)-1).permute(0, 2, 3, 1).unsqueeze(1)
    return F.grid_sample(lut.permute(0, 4, 1, 2, 3), grid, mode="bilinear",
                         align_corners=True, padding_mode="border").squeeze(2)


def read(path):
    with Image.open(path) as img:
        rgb = ImageOps.exif_transpose(img).convert('RGB')
        return to_tensor(rgb.resize((48, 48), Image.Resampling.BILINEAR))


@torch.no_grad()
def metrics(x, y, lut):
    pred = x if lut is None else render(x, lut)
    diff = pred - y
    psnr = -10*diff.square().mean((1, 2, 3)).clamp_min(1e-12).log10()
    return {'psnr': psnr.mean().item(), 'mae': diff.abs().mean().item(),
            'rmse': diff.square().mean().sqrt().item()}


def train(folder, dest):
    torch.manual_seed(121)
    torch.set_num_threads(2)
    dest.mkdir(exist_ok=True, parents=True)
    x, y = [torch.stack([read(folder/f'{i}{c}.jpg') for i in range(1500)]) for c in 'ac']
    print('Loaded', x.shape, flush=True)
    model = AdaptiveLUT()
    opt = torch.optim.AdamW([
        {'params': model.encoder.parameters(), 'lr': .003},
        {'params': model.decoder.coefficients.parameters(), 'lr': .003},
        {'params': [model.decoder.bases], 'lr': .012}], weight_decay=.0005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 36)
    history = []
    best = -float('inf')
    for epoch in range(36):
        model.train()
        losses = []
        for idx in torch.randperm(1200).split(48):
            a, b = x[idx], y[idx]
            if torch.rand(()) < .5:
                a, b = a.flip(3), b.flip(3)
            lut = model(a)
            diff = render(a, lut) - b
            # Robust RGB reconstruction plus smooth and monotone channel response.
            rec = (diff.square()+1e-6).sqrt().mean()
            mono = sum((-lut[..., c].diff(dim=c+1)).relu().mean() for c in range(3))
            loss = rec + .3*curvature_loss(lut) + .2*mono + .02*(lut-model.grid).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            losses.append(loss.item())
        schedule.step()
        model.eval()
        with torch.no_grad():
            v = x[1200:1350]
            scores = metrics(v, y[1200:1350], model(v))
        history.append(dict(epoch=epoch+1, loss=sum(losses)/len(losses), **scores))
        if scores['psnr'] > best:
            best = scores['psnr']
            chosen = epoch+1
            state = copy.deepcopy(model.state_dict())
        print(epoch+1, scores, flush=True)
    model.load_state_dict(state)
    torch.save(state, dest/'adaptive.pt')
    with torch.no_grad():
        avg = torch.cat([model(a) for a in x[:1200].split(48)]).mean(0, keepdim=True)
        a, b = x[1350:], y[1350:]
        report = dict(epoch=chosen, identity=metrics(a, b, None),
                      mean_lut=metrics(a, b, avg.expand(len(a), -1, -1, -1, -1)),
                      adaptive=metrics(a, b, model(a)))
        print(report)
    (dest/'adaptive.json').write_text(json.dumps(dict(test=report, validation=history), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--train', type=Path)
    p.add_argument('--input', type=Path)
    p.add_argument('--weights', type=Path, default=Path('weights'))
    p.add_argument('--out', type=Path, default=Path('outputs/adaptive.cube'))
    args = p.parse_args()
    if args.train:
        train(args.train, args.weights)
    elif args.input:
        model = AdaptiveLUT().eval()
        model.load_state_dict(torch.load(args.weights/'adaptive.pt', map_location='cpu', weights_only=True))
        with torch.no_grad():
            save_cube_lut(model(read(args.input)[None])[0], str(args.out))
    else:
        p.error('Choose --train or --input')
