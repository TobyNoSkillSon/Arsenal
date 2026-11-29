# Inworld Voice Isolator v1

Takes the voice out of a recording or a video's soundtrack and returns two files: the clean voice and everything that was removed. Inworld AI's offline 48 kHz voice isolator (64.0M parameters, 2026) is a band-split dual-path network over the spectrum: each 10 ms frame is cut into 46 bands, four time-and-band attention blocks and three bidirectional Mamba blocks refine them, and per-band heads predict a bounded complex mask and residual for every frequency bin. It removes noise, music, quieter other voices and room tail while keeping the speaker's timbre and the full band.

## What it is for

Inworld made it for recorded audio where quality matters more than latency: cleaning recordings before playback or publication, and speech datasets where the speaker's identity must survive. Because the background file is exactly the input minus the voice, it also pulls ambience or a backing track out of a recording.

- Noisy voice memos, calls, interviews, podcasts and lectures
- The dialogue of a video file, as a clean 48 kHz voice track
- Keeping the speaker's own voice (no re-synthesis, no bandwidth loss)
- The removed background on its own (music bed, room sound, crowd)

## Inputs and outputs

### `separate_audio` (default)

Isolates the voice and returns it with the removed background.

| Field | Type | Required | Notes |
|---|---|---|---|
| `audio` | object `{"path": "/absolute/path"}` | yes | Any audio file, or a video file (its first audio track). Up to one hour. |
| `stems` | array of `voice`, `background` | no | Which files to return. Default: both. |
| `mode` | `extract` or `remove` | no | Default `extract`: return the listed stems; `remove` returns the ones not listed. |

Returns `files`: `voice.wav` (id `voice`, label "Voice") and `background.wav` (id `background`, label "Background"), each a 48 kHz mono 32-bit float WAV with `path`, `mime` `audio/wav`, `bytes`, `sha256` and `order`. The two files add up to the 48 kHz mono input; levels are kept, nothing is clipped or normalised.

The model works at 48 kHz on one channel. Stereo is averaged to mono; another sample rate is resampled to 48 kHz with Core Audio's best converter (the maker uses torchaudio's Kaiser resampler, so resampled input differs slightly from the maker's). Clips up to 8 s go through the network in one pass; longer ones in full 8 s windows overlapping by 2 s with linear crossfades, the last window ending at the clip's end, exactly as the maker's `enhance` places them.

## Run it

MCP: `arsenal_run(model:"inworld-voice-isolator", input:{"audio":{"path":"/abs/interview.mp4"}})`

HTTP (`ARSENAL_URL` is `http://127.0.0.1:<port>`, the port from `status.json` in Arsenal's support folder; local HTTP needs no key): `curl -s "$ARSENAL_URL/arsenal/v1/models/inworld-voice-isolator/ops/separate_audio" -H 'Content-Type: application/json' -d '{"audio":{"path":"/abs/interview.mp4"},"stems":["voice"]}'`

No settings. Measured on an M5 Max (20 Nov 2026, quiet Mac at night, warm worker, lab build of this runner): a 60 s recording took 2.9 s (21× real time) at 2.3 GB of GPU memory and 3.2 GB peak footprint; a 10-minute one 29 s at 3.4 GB peak footprint.

## Limits

- Not a speaker selector: when two people talk at once it keeps the louder voice and removes one a few dB quieter; voices at similar levels usually both stay (model card).
- Does not restore missing bandwidth, clipping or codec damage: telephone or muffled audio stays muffled (restoration is planned for the maker's v2).
- Output is always 48 kHz mono float WAV, whatever the input rate and channel count.
- Up to one hour per request; both files are written when the whole clip is done (no streaming). GPU memory stays near 2.5 GB whatever the length, but the samples stay in memory: about 3.2 GB peak for a minute and 3.4 GB for ten minutes on an M5 Max.
- Input with NaN or infinite samples is refused.
- The realtime (streaming) checkpoint is not part of this model.

## Licence and credit

Apache-2.0 for the code and the weights (the repository's LICENSE is the Apache License 2.0; the card: "Code and weights are Apache-2.0"); commercial use is allowed. By Inworld AI. Training data includes Inworld's first-party and purchased data plus VocalSet (CC BY 4.0), IndicVoices-R (CC BY 4.0) and VCTK (ODC-By 1.0), as the maker's NOTICE lists (`licence/ATTRIBUTION.md`).

## Links

- Model card: https://huggingface.co/inworld/voice-isolator
- Code: https://github.com/inworld-ai/voice-isolator

## How Arsenal runs it

Source: [inworld/voice-isolator](https://huggingface.co/inworld/voice-isolator/tree/9b0285b3fe8403aa8e2f1dbb2165a80a4294c970) `denoiser.safetensors` (FP32, 256 MB), the offline checkpoint only. Get casts it to FP16 (`cast:arsenal-kit-half-v1`, 128 MB); the network computes in FP16 except the tail of each Mamba block (out_proj to its LayerNorm), which runs in float32 because the scan output reaches 2.3e5, past FP16's range. Runner: the bundled kit worker (`arsenal-worker-kit-inworld-voice-isolator`, `Workers/Kit/Sources/KitInworldVoiceIsolator`), a Swift MLX port of the maker's `model.py` and `scan.py` (inworld-voice-isolation 1.0.0); the Mamba scan is the maker's own Metal kernel through `MLXFast.metalKernel`, checked at load against a stock MLX scan that takes over if they disagree.

Parity with the maker's PyTorch code (inworld-voice-isolation 1.0.0, CPU float32) on seven clips: in exact float32 (MLX's TF32 off) the final audio matches to at most 4.8e-5 (relative L2 3.3e-5) and every stage to float32 rounding; the shipped FP16 path to relative L2 2.4e-4 to 4.4e-4 (max abs 1.2e-4 to 3.5e-4), inside a 3e-3 tolerance frozen before any optimisation ran (`log/001-port.md`, `log/002-speed.md`). Against Arsenal's other cleaners on 16 clips with known clean speech: it never lost a word (word accuracy 0.989, the same as the noisy input; RE-USE 0.945, UniPASE 0.920, MossFormer2 0.987, DeepFilterNet3 0.890) and brought speaker similarity from 0.76 to 0.84 (RE-USE 0.85, UniPASE 0.81, MossFormer2 0.78, DeepFilterNet3 0.71); it is best on music and a competing voice and weakest on loud crowd noise (`log/003-comparison.md`).

Logs: `log/001-port.md` (port and parity), `log/002-speed.md` (M5 Max optimisation), `log/003-comparison.md` (against Arsenal's other cleaners).

## Agent usage notes

As of 20 Nov 2026, from the model card, the maker's README and NOTICE, and this folder's measurements.

**Use it**
- Pass the file as it is: audio or video, any rate, mono or stereo; Arsenal converts to 48 kHz mono. [this folder, 2026-11-20]
- Ask for `"stems":["voice"]` when only the clean voice is needed; the background is input minus voice, so it costs nothing extra. [model card, 2026]

**Good and bad**
- Good at: noise, music and room tail removal with the speaker's timbre kept, at full 48 kHz. Inworld's own VIBE benchmark is the only published evaluation (ranking shown as an image, scored on an internal set that is not distributed); no independent benchmark was found. [model card, 2026, maker's claim]
- Bad at: telling two equally loud speakers apart, and restoring band-limited audio. [model card, 2026]

**Complaints, bugs and fixes**
- Not found in sources checked (the repository had two commits and one community discussion on 19 Nov 2026).
