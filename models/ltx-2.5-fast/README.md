<!-- SPDX-License-Identifier: MIT -->
# LTX-2.5 Fast

Lightricks' LTX-2.5 video model in its distilled ("Fast") form, on this Mac in Swift and MLX: a 22B joint audio-video diffusion transformer with a Gemma-4 12B text encoder, a video VAE, an audio VAE and a vocoder. From one prompt, or a prompt and a first frame, it makes a clip of up to 10 seconds together with its own synchronized soundtrack: speech, ambience and effects that match the picture.

## What it is for

Lightricks distilled LTX-2.5 to a few steps so a clip takes about a minute on a Mac, keeping sound and picture generated together rather than dubbed afterwards.

- Short clips and vertical Shorts with sound from a written scene
- Animating a still image: it becomes the clip's first frame
- Drafting shots and B-roll quickly

## Inputs and outputs

### `generate_video` (default)

Makes a clip with sound from a prompt.

| Field | Type | Required | Notes |
|---|---|---|---|
| `prompt` | string | yes | 1 to 10,000 characters. Describe the scene, action, camera and sound in full sentences. |
| `width` | integer | no | 256 to 1280, a multiple of 64. Default 512. |
| `height` | integer | no | 256 to 1280, a multiple of 64. Default 896. |
| `duration` | number | no | 1 to 10 seconds, rounded to the model's 8-frame steps. Default 5 (121 frames at 24 fps). |
| `fps` | 24, 25 or 30 | no | Default 24. |
| `seed` | integer | no | 0 to 4294967295. Empty: a new random seed, returned in the reply. |

Width x height x frames may not exceed 512 x 896 for 10 s at 24 fps; a larger request is refused before anything loads.

Returns `files`: one MP4 (`id` "video"), H.264 video at the requested size and frame rate with a 48 kHz stereo AAC track; plus `seed`, `frames`, `fps` and `seconds` (the generation time).

### `image_to_video`

Animates an image: the clip starts from it.

| Field | Type | Required | Notes |
|---|---|---|---|
| `image` | `{path}` | yes | PNG, JPEG, HEIC or any image macOS reads. It is scaled to cover `width` x `height` and centre-cropped. |
| `prompt` | string | yes | What happens next, and its sound. |
| `width`, `height`, `duration`, `fps`, `seed` | | no | As for `generate_video`. |

Returns the same as `generate_video` (the file is `animated.mp4`).

## Run it

MCP: `arsenal_run(model:"ltx-2.5-fast", input:{prompt:"A street drummer in the rain at night, neon reflections, the beat echoing off the walls", width:512, height:896, duration:5})`

HTTP (`ARSENAL_URL` is `http://127.0.0.1:<port>`, the port from `status.json` in Arsenal's support folder; local HTTP needs no key): `curl -s "$ARSENAL_URL/arsenal/v1/models/ltx-2.5-fast/ops/image_to_video" -H 'Content-Type: application/json' -d '{"image":{"path":"/Users/me/photo.jpg"},"prompt":"The wind picks up and the trees sway; birdsong."}'`

Long work returns a job: `arsenal_wait(job)`. Measured on an M5 Max (128 GB, 20 Nov 2026, warm, seed 42): 5 s at 512 x 896 in 50.8 s, 10 s in 127.9 s, sound included; loading takes about a second once the files are in the page cache. Progress reports the prompt reading, each denoising step of both stages, the upscale and the decode. The same seed and prompt give the same clip up to GPU rounding (two runs: 43.7 dB PSNR).

## Limits

- At most 10 seconds per clip, and at most 512 x 896 for 10 s at 24 fps; sides 256 to 1280 in steps of 64.
- Distilled to fixed steps: no step count, guidance or negative prompt.
- English prompts. Sound follows the prompt: say what should be heard, or it is left to chance.
- About 24 GB of memory: measured peak 23.7 GB at 512 x 896 for 5 s and 23.8 GB for 10 s (M5 Max). Arsenal refuses to load it when that does not fit in free memory.
- The first frame of `image_to_video` is the given image; later frames may drift from it.

## Licence and credit

Weights: [LTX-2.x Community License Agreement](https://huggingface.co/mlx-community/ltx-2.5-mlx-q8/blob/e7834275f7467b9b3c9425e308db815947e77b27/LICENSE.md) (`LicenseRef-LTX-2-Community-License`), not an open licence. It downloads with the weights, with Lightricks' Acceptable Use Policy (snapshot of 12 Aug 2026).

- Free to use, including commercially, for individuals and companies under US$10M yearly revenue (affiliates counted together). At or above it, any use beyond non-commercial research or personal projects needs a paid licence from Lightricks (Section 2).
- Clips: Lightricks claims no rights in them (Section 5), but the use restrictions in Attachment A and the Acceptable Use Policy apply. Among them: no deepfakes of people without their consent; content placed in public (for example a bot's posts) must say it is AI-generated; no use for training another model commercially.
- No use in a product or service that directly competes with Lightricks' commercial products without a commercial licence (Attachment A, item 20).
- Safety, watermark, provenance and disclosure features may not be removed (Section 6); Arsenal's runner removes none.
- Anyone who passes the weights on must include the licence and its restrictions (Section 3).

Credit: Lightricks (LTX-2.5); mlx-community for the MLX conversion and int8 packs; Xocialize for the Swift MLX port (Apache-2.0).

## Links

- Model card: https://huggingface.co/Lightricks/LTX-2.5
- MLX weights: https://huggingface.co/mlx-community/ltx-2.5-mlx-q8, https://huggingface.co/mlx-community/ltx-2.5-mlx-ditq8
- Swift port: https://github.com/xocialize/ltx-2-mlx-swift
- Lightricks code: https://github.com/Lightricks/LTX-2

## How Arsenal runs it

- Weights: two pinned mlx-community repositories, 43.4 GB together. `mlx-community/ltx-2.5-mlx-q8` at `e7834275` is the served int8 variant (22.8 GB: the Gemma-4 text encoder affine int8 group 64; connector, VAEs, x2 spatial upscaler, audio VAE and vocoder in BF16, the same files as the BF16 release). The int8 distilled transformer is the `transformer` asset, `mlx-community/ltx-2.5-mlx-ditq8` at `5724211c` (20.6 GB, its transformer blocks affine int8 group 64). The BF16 release `mlx-community/ltx-2.5-mlx` at `891eef81` is listed as the source of record; no runner serves it. This is a vendor int8 variant like Bielik's, not one Arsenal derives: the BF16 download would be 71 GB.
- Runner: the bundled video worker (`Workers/Video`), architecture `ltx2.5`. Its model code is the Swift MLX port by Xocialize, which checks each component against the MLX Python reference; Arsenal changed only plumbing (`Workers/Video/PORTED-FROM.md`).
- Each request runs the pipeline's own two stages: noise from the pipeline's standard generator, 8 denoising steps at half size, a 2x latent upscale, 3 refining steps at full size, then the video and audio decoders. Stages run one at a time: the transformer is dropped before the text encoder and the decoders load and comes back from the page cache to denoise, which keeps the peak at about 24 GB instead of 35 GB. As in the upstream port (parity-gated there), the BF16 connector's matrices are packed to int8 (group 64) when it loads; nothing else is re-quantized.
- Gate: `gate/gate.toml`; research log: `log/`. Speed, memory and the end-to-end checks are in `log/001-port.md`.
