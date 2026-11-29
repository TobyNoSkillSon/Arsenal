# RelayVSR

RelayVSR is a streaming four-times video super-resolution model for real-world footage from USTC (Xijun Wang, Xin Li, Zirui Lang, Suhang Yao, Haoran Li and Zhibo Chen; arXiv 2609.37850). A large and a small model relay each other. A one-step-distilled Wan2.2-TI2V-5B (5 billion parameters, LoRA merged) draws a reference latent only for sparse keyframes, every 15th frame by default. A 31.9-million-parameter Dual-Memory Video Transformer then enlarges every frame from the two references around it and the low-resolution frame itself. Arsenal runs its own MLX-Swift port of the makers' code, FP16 by default.

## What it is for

The makers built it to keep a diffusion model's detail while running the big model on a few frames only, so long clips stay fast and steady from frame to frame.

- Enlarging real-world, compressed or soft live-action video four times
- Long clips: the large model runs on one frame in 15, and memory depends on the frame size, not the clip's length
- Footage where steady detail over time matters more than the sharpest single frame

## Inputs and outputs

### `upscale_video` (default)

Enlarge a video clip, keeping its audio.

| Field | Type | Required | Notes |
|---|---|---|---|
| `video` | file `{"path":"/absolute/path"}` | yes | `video/*`, any file AVFoundation can decode; path 1 to 4096 characters |
| `scale` | number | no | 1 to 4, default 4 (the model's only factor); output height is about source height times `scale` |
| `target_height` | integer | no | 2 to 8192; replaces `scale` when given, and must be one to four times the source height |
| `seed` | integer | no | 0 to 4294967295, default 0; one seed serves the whole clip, so a run is repeatable |
| `keyframe_interval` | integer | no | 1 to 60, default 15 (the makers' `--window-size 16`); frames from one large-model keyframe to the next |

Returns `files`: one MP4 (`id` `video`, `mime` `video/mp4`, name `upscaled.mp4`) with `path`, `bytes` and `sha256`. Video is H.264, one output frame per source frame, at the source presentation timestamps shifted so the first frame is at zero, with the source's preferred orientation. Every source audio track that overlaps the video is kept and aligned to the first video frame.

The model always enlarges exactly four times. At `scale` 4 it sees the source frames as they are. For a smaller `scale` or a `target_height` below four times the source, Arsenal first reduces each source frame with PIL-style bicubic resampling to a quarter of the output height (rounded), then enlarges that four times; the output height is therefore a multiple of four. Frames are padded right and bottom by repeating edge pixels to a multiple of 8 model-input pixels, as the makers' code does, and the padding is cropped from the output. The padded output may be at most 2048 × 2048 pixels' worth (about 4.2 megapixels): a 640 × 360 source at four times fits, a 854 × 480 source does not (use `scale` 3 or lower). There is no text prompt: the checkpoint's fixed prompt embedding is always used.

The stream runs in windows of `keyframe_interval` + 1 frames that share their end frames: the large model draws the first frame's reference, then the window's last frame's, and the small model decodes the frames between against both. Output frames therefore arrive in groups once each window's end frame has been read.

## Run it

MCP: `arsenal_run(model:"relayvsr", input:{"video":{"path":"/absolute/clip.mov"}})`.

HTTP (`ARSENAL_URL` is `http://127.0.0.1:<port>`, the port from `status.json` in Arsenal's support folder; local HTTP needs no key): `curl -s "$ARSENAL_URL/arsenal/v1/models/relayvsr/ops/upscale_video" -H 'Content-Type: application/json' -H 'Prefer: respond-async' -d '{"video":{"path":"/absolute/clip.mov"},"target_height":1080}'`, then poll `GET $ARSENAL_URL/arsenal/v1/jobs/<id>`.

The operation has a one-hour timeout.

## Limits

- It is generative: it invents plausible detail at the output size rather than recovering it. Do not use it where exact detail matters.
- For live action. On anime, cartoons, motion graphics, interface captures and text it paints flat colour and line art as photographic texture.
- It enlarges four times only; smaller factors reduce the source first, which discards source detail.
- At most about 4.2 megapixels per padded output frame; output files at most 4 GiB.
- With the same seed, Arsenal's keyframe noise differs from the makers' PyTorch run, so outputs match theirs closely but not bit for bit.

## Licence and credit

`LicenseRef-RelayVSR-Unstated`, not for commercial use. RelayVSR's code is Apache-2.0 (github.com/kopperx/RelayVSR) and its keyframe model builds on Wan2.2-TI2V-5B (Apache-2.0, Wan team), but the RelayVSR weights on Hugging Face (`kopper/RelayVSR`) carry no licence, so their terms are unclear: use them only for your own experiments. The Wan code is modified from Diffusers (Apache-2.0); the decoder follows FlashVSR (Apache-2.0). Credit USTC and cite the paper:

```bibtex
@misc{wang2026relayvsr,
  title={RelayVSR: Large-Small Model Collaboration for Efficient Real-World Video Super-Resolution},
  author={Xijun Wang and Xin Li and Zirui Lang and Suhang Yao and Haoran Li and Zhibo Chen},
  year={2026},
  eprint={2609.37850},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2609.37850}
}
```

## Links

- Weights: https://huggingface.co/kopper/RelayVSR/tree/d43dc5545f9a3bd1c7730b68ebff4ab1f9199bd1
- Code: https://github.com/kopperx/RelayVSR/tree/e856773350f53036d825404c9ea9228e6dffadca
- Project page: https://kopperx.github.io/RelayVSR/
- Paper: https://arxiv.org/abs/2609.37850

## How Arsenal runs it

Checkpoint: `kopper/RelayVSR@d43dc5545f9a3bd1c7730b68ebff4ab1f9199bd1`, two files: `wan.safetensors` (10.07 GB, BF16, with its configuration and the prompt embedding, so no text encoder is needed) and `flash.safetensors` (0.13 GB, FP32). SHA256s and exact byte counts are in `model.toml`. Inference needs no VAE: Wan's output latents go straight to the decoder, which produces RGB. Get casts both files to FP16 in place (`cast:restoration-relayvsr`); nothing is quantized and no int8 or int4 tier is offered. Port: Arsenal's own MLX-Swift code in `Workers/Restoration/Sources/RelayVSRNative`, from the makers' code at `e856773`; the source closure and substitutions are in `Workers/Restoration/PORTED-FROM.md`, its licence and notice in `Workers/Restoration/LICENSE-upstream-RelayVSRNative`. The makers' CUDA Triton window-attention kernels run as exact dense attention per query tile under the makers' own window mask. The native worker uses MLX Swift for all model execution, with AVFoundation video I/O and the source soundtrack kept by `MediaBridge.keepAudio`, shared with FlashVSR, SeedVR2 and RIFE.

The whole clip is one stream with one seed: Wan's key/value ring of the last four keyframes carries across the clip, and each window's decoder starts a fresh two-frame history against its two keyframes, as the makers' `CollaborativeFrameStream` does. Noise for each keyframe comes from its own key derived from the seed. During a run MLX's freed-buffer cache is held to 2 GiB. Cancellation is checked before every keyframe and every frame decode. If a keyframe latent or a decoded frame holds non-finite values, the job fails with `invalid_model_output` rather than writing a damaged video; on the smoke clip the Wan residual stream peaked at 856, far inside FP16's range. The runner is `native` (Swift, restoration worker, sequential only, macOS 26 or later).

Verification: `RelayVSRTests.componentsMatchMakerReference` runs each FP16 component on the makers' own saved inputs and noise, captured once from their PyTorch code on MPS at BF16, with bounds fixed before the run (relative L2 at most 0.05, cosine at least 0.999). Every component passed: Wan's prediction over six keyframes within 0.013, the decoder within 0.006, the whole relay stream 0.0073. The recipe and numbers are in `log/001-native.md`, the evidence in `gate/parity-fp16.json`.
