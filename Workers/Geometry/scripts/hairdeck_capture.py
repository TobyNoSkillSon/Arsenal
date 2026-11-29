# SPDX-License-Identifier: MIT
"""Reference tensors for the HairDeck port, from the maker's own code (github.com/hyz317/HairDeck @ cb20f70) on Apple
MPS under its bf16 autocast (hairdeck.dev.amp), the precision the release runs at.

Run (outside the repository's tracked tree; HAIRDECK_ROOT laid out as the maker's downloader does):
  HAIRDECK_ROOT=lab/hdroot HAIRDECK_DINOV3_REPO=lab/ref/dinov3 \
    scripts/mlock gpulock hairdeck-ref -- lab/venv/bin/python -I Workers/Geometry/scripts/hairdeck_capture.py \
      lab/ref/HairDeck IMAGE.png lab/hairdeck-ref.safetensors

Captured once, per component, on fixed inputs (each component's input is the reference output of the one before, so
the components are compared in isolation):
  crop      the 448 px model input from the RGBA image and a fixed box (hairdeck.data.illus.crop_white after composite)
  dino      DinoEncoder tokens (1, 789, 1024)
  dit       ImgSetDiT velocity at t = 0.7 for fixed noise, conditional and null rows (2, 192, 40)
  tokens    the 50-step Euler CFG 2 sample from seed 0 (1, 192, 40) (the input of the next three)
  vae       card-VAE decode of the existing tokens: point counts and the (k, 128, 5) features after de-standardising
  color     colour-model Lab output (1, 192, 16, 3) for the cleaned, signed tokens and the crop's matte
  chain     ChainDiT velocity at t = 0.6 for fixed noise (2, 48, 27)
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

ref, image_path, out_path = sys.argv[1:4]
sys.path.insert(0, ref)
from hairdeck import dev, paths  # noqa: E402
from hairdeck.ckpt import load as load_ckpt  # noqa: E402
from hairdeck.cards.tokens import LatentDecoder, clean_tokens, sign_token_normals, tokens_to_cards  # noqa: E402
from hairdeck.data.crop import apply_crop, composite  # noqa: E402
from hairdeck.data.illus import crop_white  # noqa: E402
from hairdeck.infer.image import argparse_ns, euler_cfg  # noqa: E402
from hairdeck.models.colormodel import load_color_dit  # noqa: E402
from hairdeck.models.imgmodel import DinoEncoder, ImgSetDiT  # noqa: E402
from hairdeck.models.tokenizer import LatentTokenizer  # noqa: E402
from hairdeck.spring.chaindit import ChainDiT  # noqa: E402

D = dev.select('mps')
torch.manual_seed(0)
out = {}


def keep(name, t):
    out[name] = t.detach().float().cpu().contiguous()


# --- crop: an RGBA character image, its alpha as the person matte, a fixed square box around the head
im = Image.open(image_path).convert('RGBA')
rgba = np.asarray(im)
rgb, alpha = rgba[..., :3].copy(), rgba[..., 3].copy()
H, W = alpha.shape
box = (0.18 * W, 0.02 * H, 0.18 * W + 0.66 * W, 0.02 * H + 0.66 * W)
full = np.asarray(composite(Image.fromarray(np.concatenate([rgb, alpha[..., None]], -1), 'RGBA')))
crop = crop_white(full, box, 448)
matte = np.asarray(apply_crop(Image.fromarray(alpha), box, 448, resample=Image.Resampling.NEAREST)) > 127
keep('crop', torch.from_numpy(crop.astype(np.float32)))
keep('matte', torch.from_numpy(matte.astype(np.float32)))
keep('box', torch.tensor(box, dtype=torch.float32))
keep('image', torch.from_numpy(rgba.astype(np.float32)))

ck = load_ckpt(paths.ckpt('image_model', 'model.safetensors'))
a = argparse_ns(ck['args'])
tok = LatentTokenizer(json.load(open(paths.data('token_stats_head.json'))),
                      json.load(open(paths.ckpt(a.vae, 'latent_stats_head.json'))), device=D)
enc = DinoEncoder(a.dino, a.res).to(D)
model = ImgSetDiT(tok.dim, a.dim, a.depth, a.heads, enc_dim=enc.dim, n_ctx=enc.n_tokens).to(D).eval()
model.load_state_dict(ck['ema'])
img = torch.from_numpy(crop.copy()).permute(2, 0, 1)[None].to(D)

with torch.no_grad(), dev.amp(D):
    tokens = enc(img)
    keep('dino', tokens)
    ctx = model.encode_cond(tokens)
    g = torch.Generator().manual_seed(7)
    x = torch.randn((1, 192, tok.dim), generator=g).to(D)
    t = torch.full((2,), 0.7, device=D)
    v = model(torch.cat([x, x]), t, torch.cat([ctx, ctx]), torch.tensor([False, True], device=D)).float()
    keep('dit.x', x)
    keep('dit.v', v)
    x0 = torch.randn((1, a.nmax, tok.dim), generator=torch.Generator().manual_seed(0)).to(D)
    keep('x0', x0)
    xs = euler_cfg(model, ctx, x0, 50, 2.0)
keep('tokens', xs)

# --- card VAE decode of the sampled tokens
vae = LatentDecoder(paths.ckpt(a.vae), D)
d = tok.decode(xs.float())
js = torch.nonzero(d['exist'][0])[:, 0]
z = d['z'][0, js].float()
m = vae.vae.model
with torch.no_grad():
    ns = (m.n_head(z).argmax(-1) + 1).clamp(min=3)
    ar = torch.arange(vae.vae.L, device=D)
    mask = ar[None] < ns[:, None]
    u = (ar[None].float() / (ns[:, None].float() - 1).clamp(min=1)).clamp(max=1.0) * mask
    with dev.amp(D):
        feat = m.decode(z, u, mask)
    feat = vae.vae.norm.inv(feat.float())
keep('vae.z', z)
keep('vae.n', ns.float())
keep('vae.feat', feat * mask[..., None])
cards = tokens_to_cards(tok, xs, vae, fix=True)[0]
json.dump([[c.tolist(), s] for c, s in cards], open(os.path.splitext(out_path)[0] + '-cards.json', 'w'))

# --- colour model on the cleaned, signed tokens
color, _ = load_color_dit(paths.ckpt('color_model', 'model.safetensors'), tok.dim, D)
with torch.no_grad(), dev.amp(D):
    cctx = color.encode_ctx(enc(img.float()), img.float(), torch.from_numpy(matte)[None].to(D))
    xc = sign_token_normals(tok, clean_tokens(tok, xs.float()))
    lab = color(xc, cctx)
keep('color.x', xc)
keep('color.lab', lab)

# --- chain DiT one step
cc = load_ckpt(paths.ckpt('chain_model', 'model.safetensors'))
ca = argparse_ns(cc['args'])
chain = ChainDiT(cc['dim'], ca.dim, ca.depth, ca.heads).to(D).eval()
chain.load_state_dict(cc['ema'])
with torch.no_grad(), dev.amp(D):
    cx = clean_tokens(tok, xs.float())
    cctx2 = chain.encode_cond(cx)
    xn = torch.randn((1, 48, cc['dim']), generator=torch.Generator().manual_seed(11)).to(D)
    t = torch.full((2,), 0.6, device=D)
    v = chain(torch.cat([xn, xn]), t, torch.cat([cctx2, cctx2]), torch.tensor([False, True], device=D)).float()
keep('chain.cond', cx)
keep('chain.x', xn)
keep('chain.v', v)
# the whole chain sample (Pipeline.chains: Euler 50, CFG 2) from the seed-0 noise fm_sample draws
with torch.no_grad(), dev.amp(D):
    xc0 = torch.randn((1, 48, cc['dim']), generator=torch.Generator().manual_seed(0)).to(D)
    xcs = euler_cfg(chain, cctx2, xc0, 50, 2.0)
keep('chain.x0', xc0)
keep('chain.sample', xcs)

save_file(out, out_path, metadata={'source': 'hyz317/HairDeck@cb20f70 on MPS bf16 autocast', 'torch': torch.__version__})
print({k: tuple(v.shape) for k, v in out.items()}, len(cards), 'cards')
