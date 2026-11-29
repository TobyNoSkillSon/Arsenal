# SPDX-License-Identifier: MIT
"""Capture Solv3R reference tensors with the maker's PyTorch code on MPS in bf16 (weights cast to bf16, MPS bf16
autocast as the maker's CUDA protocol; the three tiny output layers keep their fp32 weights and run outside autocast,
as upstream disables autocast there).

usage: python -I ref_capture.py <solv3r repo> <weights.safetensors> <out_dir> <image>...
"""
import os
import sys

repo, weights, out_dir, *images = sys.argv[1:]
sys.path.insert(0, repo)

import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

_orig_autocast = torch.amp.autocast


class _patched_autocast(_orig_autocast):
    def __init__(self, device_type, *a, **k):
        if device_type == "cuda" and k.get("enabled") is False:
            device_type = "mps"
        super().__init__(device_type, *a, **k)


torch.amp.autocast = _patched_autocast

from solv3r.images import load_images  # noqa: E402
from solv3r.model import Solv3R, remap_checkpoint, cameras_from_pose_enc  # noqa: E402

dev = "mps"
model = Solv3R()
model.load_state_dict(remap_checkpoint(load_file(weights)), strict=True)
model.requires_grad_(False).eval()
model = model.to(dev).to(torch.bfloat16)
net = model.net
for m in (net.ray_head.head, net.depth_head.output_block, net.camera_head.fc_pose):
    m.float()
net.block.target_rms.data = net.block.target_rms.data.float()


def ac():
    return torch.autocast("mps", dtype=torch.bfloat16)


out = {}
imgs = load_images(images)
S, _, H, W = imgs.shape
print("images", tuple(imgs.shape))
out["images"] = imgs.float()

with torch.no_grad():
    # pos-embed interpolation (tiny; computed on CPU in float32 from the bf16 parameter, as upstream calls .float())
    enc = net.encoder
    pe = enc.pos_embed.detach().float().cpu()
    enc_cpu_pos = enc.pos_embed
    enc.pos_embed = torch.nn.Parameter(pe)
    dummy = torch.zeros(1, (H // 14) * (W // 14) + 1, 768)
    out["pos_embed"] = enc.interpolate_pos_encoding(dummy, H, W).float()
    enc.pos_embed = enc_cpu_pos

    # encoder tokens (patch features after the affine-free norm). The pos-embed bicubic-antialias resize is not on MPS:
    # run that tiny op on CPU by patching interpolate_pos_encoding with the captured result.
    pe_dev = out["pos_embed"].to(dev)
    enc.interpolate_pos_encoding = lambda x, h, w: pe_dev.to(x.dtype)
    with ac():
        x = imgs.to(dev)
        tokens = net.encode_images(x)
    out["enc_tokens"] = tokens.float().cpu()
    with ac():
        x0 = torch.cat([net.view_tokens(S, True), tokens], dim=1).float()
        pos = net.rope_positions(S, H, W, dev)
    from solv3r.model import Context
    ctx = Context(x0, pos, H, W)
    out["x0"] = x0.cpu()
    out["pos"] = pos.cpu().to(torch.int32)

    # one solver call, then the chain with residuals
    z = model.start(ctx)
    res = []
    states = {}
    with ac():
        for call in range(1, 65):
            zn = model.step(z, ctx)
            res.append(float((zn.float() - z.float()).norm() / z.float().norm()))
            z = zn
            if call in (1, 2, 8, 16, 32, 64):
                states[call] = z.float().cpu()
    for k, v in states.items():
        out[f"z{k}"] = v
    out["residuals"] = torch.tensor(res)
    stop = next(i + 1 for i, r in enumerate(res) if i + 1 >= 4 and r < 0.02)
    print("residuals", [round(r, 4) for r in res[:24]], "adaptive stop at", stop)
    out["adaptive_stop"] = torch.tensor([stop])

    # heads on the 16-call state (the torch state, so the Swift heads see the same input)
    z16 = states[16].to(dev)
    with ac():
        pred = net.decode(z16, H, W, pos)
        ray_tokens = net.ray_head.tokens(z16, pos)
        depth_tokens = net.depth_head.tokens(z16, pos)
    for k in ("depth", "depth_conf", "rays", "world_points", "pose_enc"):
        out[k] = pred[k].float().cpu()
    out["ray_tokens"] = ray_tokens.float().cpu()
    out["depth_tokens"] = depth_tokens.float().cpu()
    c2w, K = cameras_from_pose_enc(pred["pose_enc"], (H, W))
    out["c2w"], out["K"] = c2w.float(), K.float()
    print("pose_enc", pred["pose_enc"].float().cpu().numpy().round(3))
    print("depth range", float(pred["depth"].min()), float(pred["depth"].max()))

os.makedirs(out_dir, exist_ok=True)
save_file({k: v.contiguous() for k, v in out.items()}, os.path.join(out_dir, "reference.safetensors"))
print("saved", sorted(out))
