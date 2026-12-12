# Changelog

## 1.0.6

- Licence fix: MoGe-3 ViT-L's weights are now labelled CC BY-NC-SA 4.0, non-commercial use only, in the catalogue, its model card and the README. Microsoft published the official weights under that licence on 11 Dec 2026 and states that MoGe's MIT licence covers only its code; the converted weights Arsenal downloads carry the same terms. Earlier versions labelled them MIT and said commercial use was allowed. Catalogue sequence 90.

## 1.0.5

- New: Inworld Voice Isolator v1 takes the voice out of a noisy recording or video and returns the clean voice and the removed background as two 48 kHz files (a 256 MB download, Apache 2.0). It matches Inworld's own model to within 0.05% and runs about 22 times faster than real time on an M5 Max.
- New: LTX-2.5 Fast makes a video with a matching soundtrack from a prompt, or from a picture and a prompt: up to 10 seconds at 24 fps. About 51 s for a 5 s 512 x 896 clip on an M5 Max, 24 GB of memory, a 43 GB download. Its weights come under the LTX-2.x Community License: free below US$10M yearly revenue, AI-made clips placed in public must say so.
- New in the catalogue since 1.0.4: Solv3R (several photos to a 3D scene), CoLa3D (a picture to a 3D object), ReLift (3D point tracks through occlusion), HairDeck (a character picture to hair cards), RelayVSR (video upscaling), Z-Image Turbo and NitroFusion 2 (fast image generation), Mirage (describes pictures), Bielik 11B v3.0 Instruct (Polish chat and proofreading) and Qwen3.8 27B.
- Faster: Qwen3 Reranker 8B reranks with a shared-prefix fast path by default, and FLUX 3 and SeedVR2 take checked fast paths that fall back to the stock path on any mismatch.
- FLUX 3 Image Klein no longer asks for the maker's 9B prompt upsampler, which Arsenal does not ship: its card and the Arsenal skill tell agents to write the full scene caption themselves, with three worked examples.
- Make Music takes a long style prompt, and when a field is too long it says which one and by how much.
- `/models` rows say whether a model is installed, and docs/API.md says what `local` means.
- `arsenal_run` accepts `out_dir` and copies the result there.
- Arsenal pauses generation while Heimdall speaks (also Heimdall T3, whose pause flag 1.0.4 never found), and asks Heimdall for room before a load that does not fit.
- With many agents connected, Arsenal no longer turns new ones away. It holds up to 256 MCP sessions (1.0.4 held 32), and when full it frees the least recently used session idle for five minutes with no request or job running, even if its agent is still listening; that agent simply reconnects. If every session really is busy, the refusal names which apps hold them, and `arsenal_status` lists sessions per app. Past 512 connections it answers 503 instead of dropping the connection.
- Arsenal checks for updates every time it opens, not only every three days.
- A model loaded by hand or by an agent now unloads itself after 15 idle minutes, like a model loaded for a request; Keep Hot still keeps one loaded. Agents are told to unload a model when they are done with it.
- Adding a model with the kit no longer puts anything in the Hugging Face cache: its weights download once into Arsenal's own folder, and the kit removes that download once Arsenal has the model.
- Fixes: open MCP streams survive the hourly purge, media sent inline for embeddings or OCR is deleted after the request, generated audio is decoded off the main thread, tool windows read memory as "Needs 5.96 GB of memory; 2.90 GB free", and `/status` reports the real build number.
- Every model family's licence text now ships inside the app. About 57,000 lines of dead code, lab switches and the removed DFlash chat engine are gone.

## 1.0.4

- With many models on the table, hovering or scrolling the Models table no longer makes the menu lag, and moving up and down the main menu afterwards stays smooth.
- Sending feedback is one line: `curl -d "arsenal: what happened" https://tobynoskillson.com/api/feedback`, with `-F file=@shot.png` for a screenshot. Agents learn this from Arsenal's skill and MCP instructions.

## 1.0.3

- A job's peak memory in Activity is now the most RAM the model's process actually held during that job, as macOS counts it. 1.0.2 showed MLX's own peak, which also counts reusable cache and read about 16% high on large video jobs.
- Analysis models such as the voice-gender classifier no longer show a "× real time" speed; they read in requests per minute, like other models that don't make audio.

## 1.0.2

- FlashVSR v1.1 joins the catalogue: it upscales live-action video up to four times in one streaming pass (3.5 GB). It invents detail, so it is not for anime, graphics or text.
- Activity shows each model's memory: its weights, the working memory of the job under way, and the job's peak.
- Speech and sound speed reads as real time ("1.2× real time"). 1.0.1 counted idle gaps between requests, so a fast model could look slow.

## 1.0.1

- Make Music works with ACE-Step 1.5 Turbo, YuE2 3B and MiniMax Music 3. In 1.0 the window refused them because they return a finished song file rather than streamed audio; agents and the HTTP API were not affected. A batch now gives one take per song.
- Arsenal no longer deletes a model's weights when the catalogue stops listing it. The model stays in your table as "No longer in the catalog", and its weights go only when you delete them.
- The menu stays responsive while models run: Arsenal reads the Launch at Login state once and refreshes it in the background instead of asking macOS on every menu refresh.
- Support the Developer has a quiet warm accent.

## 1.0.0

The first public release.

- A menu-bar app that runs AI models on your Mac, on device: transcription and speaker turns, voices and voice cloning, document reading and extraction, translation, image generation and editing, background removal, upscaling and restoration, music, audio separation and enhancement, detection, segmentation and depth, embeddings and reranking, typed decisions, video frame interpolation, image to 3D, forecasting and protein models.
- A signed catalogue of 102 models, 370 GB if you get every one. Each downloads on demand from Hugging Face at a pinned revision, checked file by file, and runs at 16-bit by default (Fish Audio Drama 3 at its maker's 4-bit release). Get more models shows each model's size, licence, limits and any licence conditions before you download it. FLUX 3 Image Klein, SAM 3.1, SAM Audio Large, TRELLIS.2 4B and IDOL are gated: you accept the maker's terms on Hugging Face and Arsenal downloads with your read token.
- Task windows (Speak, Make Music, Make a Sound, Make an Image, Transcribe and more) build their controls from what the chosen model can do.
- Agents get the same models over MCP (fifteen tools, a bundled stdio bridge `arsenal-mcp`) and scripts over a local HTTP API with a bearer token. Downloads need the user's yes.
- Add your own model as a folder, without reinstalling: Arsenal validates it, and code that is not part of the signed app runs only after you approve that exact version.
- Before loading, Arsenal compares a model's peak memory with the RAM free and asks before falling back to swap.
- Updates come from GitHub Releases, signed with the same certificate as the app; the previous version is kept for rollback.
