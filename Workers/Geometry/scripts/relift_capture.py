# SPDX-License-Identifier: MIT
"""Reference captures for the ReLift port: the makers' PyTorch code on MPS under FP16 autocast.

    python -I relift_capture.py <relift repo> <alltracker repo> <corrector .pt> <alltracker .pth> <video> <out dir>

Writes <out>/corrector.safetensors, <out>/alltracker.safetensors and <out>/lift.safetensors (inputs, intermediates and
outputs; float32 containers of the 16-bit results).
"""
import os
import sys

import numpy as np
import torch
from safetensors.torch import save_file as _save


def save_file(d, path):
    _save({k: v.detach().cpu().float().contiguous() for k, v in d.items()}, path)

relift_repo, alltracker_repo, corrector_pt, alltracker_pth, video, out = sys.argv[1:7]
sys.path.insert(0, relift_repo)
sys.path.insert(0, alltracker_repo)
os.makedirs(out, exist_ok=True)
dev = torch.device("mps")
torch.manual_seed(0)
np.random.seed(0)
torch.Tensor.cuda = lambda self, *a, **k: self          # AllTracker's get_fmaps calls .cuda(); everything is on MPS already


def f32(t):
    return t.detach().float().cpu().contiguous()


# ---------------------------------------------------------------- corrector
from relift.model import Corrector  # noqa: E402
from relift.features import interp_init, features_clean, S as FEAT_S  # noqa: E402

ck = torch.load(corrector_pt, map_location="cpu", weights_only=False)
model = Corrector(**ck["config"])
model.load_state_dict(ck["state_dict"])
model = model.eval().to(dev)

B, T, P = 2, 48, 256
g = torch.Generator().manual_seed(1)
# smooth trajectories in front of the camera, scale ~1 (normalised by the reference median depth)
t = torch.linspace(0, 1, T)[None, :, None, None]
base = torch.randn(B, 1, P, 3, generator=g) * torch.tensor([0.4, 0.3, 0.1]) + torch.tensor([0.0, 0.0, 1.0])
vel = torch.randn(B, 1, P, 3, generator=g) * 0.15
wig = torch.sin(t * 6.28 * torch.rand(B, 1, P, 1, generator=g) * 3) * 0.03
Ytrue = base + vel * t + wig
origin = torch.cumsum(torch.randn(B, T, 3, generator=g) * 0.01, 1)
origin = origin - origin[:, :1]
obs = torch.rand(B, T, P, generator=g) > 0.3
for b in range(B):                                     # a long occlusion for a quarter of the tracks
    obs[b, 10:30, : P // 4] = False
obs[:, 0] = True
d = Ytrue - origin[:, :, None, :]
ray = d / d.norm(dim=-1, keepdim=True)
noise = torch.randn(B, T, P, 1, generator=g) * 0.02
Y = (origin[:, :, None, :] + ray * (d.norm(dim=-1, keepdim=True) * (1 + noise))) * obs[..., None]
ray = ray * obs[..., None]
x_start, gap = interp_init(Y, obs)
feats, anchor = features_clean(x_start, Y, obs, gap, ray, origin)
with torch.no_grad():
    fd, ad = feats.to(dev), anchor.to(dev)
    # the first block's input, for a stage check
    K = model.chunk
    L = T // K
    with torch.autocast("mps", dtype=torch.float16):
        x = fd.permute(0, 2, 1, 3).reshape(B, P, L, K * 14)
        from relift.model import sinusoid
        x = model.embed(x)
        x = x + sinusoid(torch.arange(L, device=dev), model.dim, 1000.0)[None, None].to(x.dtype)
        x = x + model.point(sinusoid(ad * 8.0, 32).flatten(-2).to(x.dtype))[:, :, None, :]
        x0 = x
        x1 = model.blocks[0](x)
        u = model(fd, ad)
    xout = x_start + u.float().cpu() / FEAT_S
save_file({"Y": Y, "obs": obs.float(), "ray": ray, "origin": origin, "x_start": x_start, "gap": gap.float(),
           "feats": feats, "anchor": anchor, "tokens0": f32(x0), "block0": f32(x1), "u": f32(u), "x": xout.float()},
          os.path.join(out, "corrector.safetensors"))
print("corrector", tuple(u.shape), float(u.abs().max()))

# ---------------------------------------------------------------- AllTracker
import cv2  # noqa: E402
import nets.alltracker as nat  # noqa: E402
from nets.alltracker import Net  # noqa: E402

cap = cv2.VideoCapture(video)
frames = []
while len(frames) < 24:
    ok, im = cap.read()
    if not ok:
        break
    frames.append(cv2.resize(im[..., ::-1], (256, 232), interpolation=cv2.INTER_AREA))
frames = np.stack(frames).astype(np.uint8)                                   # (24, 232, 256, 3)
net = Net(16, init_weights=False)
state = torch.load(alltracker_pth, map_location="cpu", weights_only=False)
net.load_state_dict(state["model"], strict=True)
net = net.eval().to(dev)

rec = {}
orig_corr_call = nat.CorrBlock.__call__


def corr_call(self, coords, dilation=None):
    r = orig_corr_call(self, coords, dilation)
    if "corr0" not in rec:
        rec["corr0"] = f32(r)
    return r


nat.CorrBlock.__call__ = corr_call
orig_update = net.update_block.forward


def update(*a, **k):
    r = orig_update(*a, **k)
    if "flowfeat0" not in rec:
        rec["flowfeat0"] = f32(r)
    return r


net.update_block.forward = update
orig_fmaps = net.get_fmaps


def get_fmaps(*a, **k):
    r = orig_fmaps(*a, **k)
    rec["fmaps"] = f32(r)
    return r


net.get_fmaps = get_fmaps
orig_window = net.forward_window


def window(*a, **k):
    r = orig_window(*a, **k)
    n = sum(1 for key in rec if key.startswith("flows8_w"))
    rec[f"flows8_w{n}"] = f32(r[2])
    rec[f"visconfs8_w{n}"] = f32(r[3])
    return r


net.forward_window = window
x = torch.from_numpy(frames).float().permute(0, 3, 1, 2)[None].to(dev)
with torch.no_grad(), torch.autocast("mps", dtype=torch.float16):
    flows, visconf, _, _ = net(x, iters=4, sw=None, is_training=False)
rec["frames"] = torch.from_numpy(frames.astype(np.float32))
rec["flows"] = f32(flows[0])
rec["visconf"] = f32(visconf[0])
save_file(rec, os.path.join(out, "alltracker.safetensors"))
print("alltracker", {k: tuple(v.shape) for k, v in rec.items()})

# ---------------------------------------------------------------- lift (float32 CPU; tracks avoid half-pixel ties)
from relift.rays import build_rays  # noqa: E402

T2, H2, W2 = 5, 6, 7
gg = torch.Generator().manual_seed(2)
ys, xs = torch.meshgrid(torch.arange(H2).float(), torch.arange(W2).float(), indexing="ij")
grid = torch.stack([xs, ys], -1)
tracks = grid[None] + torch.randn(T2, H2, W2, 2, generator=gg) * 1.3
tracks[0] = grid
depth = 1 + torch.rand(T2, H2, W2, generator=gg) * 3
Kmat = torch.tensor([[6.0, 0, 3.1], [0, 5.5, 2.4], [0, 0, 1]]).repeat(T2, 1, 1)
Kmat[:, 0, 0] += torch.arange(T2) * 0.1
poses = torch.eye(4).repeat(T2, 1, 1)
for i in range(T2):
    a = 0.05 * (i + 1)
    R = torch.tensor([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], dtype=torch.float32)
    poses[i, :3, :3] = R
    poses[i, :3, 3] = torch.tensor([0.1 * i, -0.05 * i, 0.02 * i + 0.3])
win = dict(tracks=tracks, vis=torch.ones(T2, H2, W2), depth=depth, intrinsics=Kmat, poses=poses, T=T2, H=H2, W=W2)
o, dd, rr = build_rays(win)
save_file({"tracks": tracks, "depth": depth, "intrinsics": Kmat, "poses": poses, "origin": o, "direction": dd, "distance": rr},
          os.path.join(out, "lift.safetensors"))
print("lift ok")
