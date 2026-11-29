# Mirage

Mirage is Cactus Compute's 51.3M-parameter multi-task vision model. A convolutional and attention image encoder (a 512-pixel stem, 16 gated-convolution blocks with Walsh-Hadamard channel mixing, 12 attention blocks) feeds a detection and mask head, an OCR line reader and an 8-layer text decoder. The decoder writes what it sees as structured lines that point at the detector's own boxes, so one call returns a whole record: the scene, named objects with boxes, masks and attributes, relations between them, the text it can read with line boxes, and a short reasoning trace. It writes its names and attributes in 11 languages.

## What it is for

- Turn a photo or a screenshot into one JSON record another program or model can read: what is where, what it looks like, what it says.
- Read printed text with its line boxes, such as a receipt, an invoice or a sign.
- Get object masks as polygons or COCO run-length bitmaps together with the names, in one pass.

The maker publishes no detection, OCR or caption benchmark. Its only evaluation: a small language model reading Mirage's record answered 31.3 VQAv2 consensus on 256 questions, against 22.2 when it read another image's record.

## Inputs and outputs

### `describe_image`

| Field | Type | Required | Notes |
|---|---|---|---|
| `image` | file | yes | `{"path":"/absolute/path"}`; `image/png` or `image/jpeg`, at most 16 megapixels. EXIF orientation is applied. |
| `language` | string | no | `en` (default), `es`, `fr`, `pt`, `de`, `it`, `nl`, `pl`, `ru`, `ar`, `zh`: the language of names, attributes and reasoning. |
| `keywords` | list of strings | no | Up to 64 words or phrases the decoder prefers when naming things (a bias, not a filter). |
| `sections` | list | no | Any of `scene`, `objects`, `regions`, `text`, `relations`, `events`, `reasoning`; default all. Asking for fewer also stops generation earlier. |
| `fields` | list | no | Object fields: `bbox`, `score`, `point`, `position`, `description`, `count`, `mask`; default all but `point`. |
| `mask_format` | string | no | `largest` (default, one polygon), `merged` (one ring), `polygons` (every piece), `bitmap` (COCO RLE at image size). |
| `conf`, `text_conf` | number | no | 0–1, default 0.3: minimum detection score for objects and for text lines. |
| `max_objects`, `max_text_lines` | integer | no | Caps of 64 and 32 by default. |
| `iou`, `nms`, `agnostic_nms` | | no | Duplicate removal: boxes of the same name overlapping by IoU ≥ 0.7 are dropped (default on); `agnostic_nms` compares across names. |
| `keyword_bias` | number | no | 0–100, default 2.0. |
| `mask_threshold`, `mask_tolerance` | number | no | Mask probability threshold (0.5) and polygon simplification tolerance in mask cells (0.15). |
| `max_tokens` | integer | no | Cap on generated tokens (model maximum 1,534). |

Returns the record as JSON. Coordinates are integers 0–1000 as fractions of the image's width (x) and height (y), origin top-left.

- `scene`: key/value pairs such as `setting`, `surface`, `lighting`.
- `objects`: `id`, `name`, `bbox` `[x1, y1, x2, y2]`, `score` (the detector's, 0–1), `mask` (a flat `[x, y, x, y, …]` polygon, a list of polygons, or `{"size":[H,W],"counts":[…]}`), `position` (a phrase such as `on counter`), `description` (attribute pairs), and `count` when one line names a group. One decoder line can point at several boxes; each box then becomes its own entry with the same `id`.
- `regions`: things the decoder named without a box (`id`, `name`, attributes).
- `text`: OCR lines, `string`, `bbox`, `score`, and `on` when the decoder tied the text to an object.
- `relations`: `subject`, `predicate`, `object` (object ids); `events`: `actor`, `action`, optional `target`.
- `reasoning`: the decoder's short trace, or `null`.

Arsenal reproduces the maker's engine step by step: the same letterbox (content top-left on a 512 × 512 canvas, grey padding), the same integer resize (OpenCV area and bilinear rules), greedy decoding with the engine's keyword bias and repeat guard, and the engine's text-to-JSON rules, so options behave as in `cactus.Mirage().describe()`.

## Run it

MCP: `arsenal_run(model:"mirage", operation:"describe_image", input:{"image":{"path":"/absolute/path/photo.jpg"}})`

HTTP: `curl -s "$ARSENAL_URL/arsenal/v1/models/mirage/ops/describe_image" -H 'Content-Type: application/json' -d '{"image":{"path":"/absolute/path/photo.jpg"},"sections":["scene","objects","text"],"mask_format":"bitmap"}'`

There are no settings. Requests run one at a time and time out after 300 s.

## Limits

- Object names are often wrong: it called the two cats of the COCO two-cats photo "puppies" (the maker's own app, which runs a 2-bit export, calls them "dogs").
- Arsenal runs the maker's full-precision weights rounded to FP16. The maker's app runs a 2-bit export of the same checkpoint, which computes materially different features, so Arsenal's records differ from the app's for the same image.
- The `form` (extract) mode of the maker's engine, constrained fields with probabilities, is not offered.
- Each image is fitted into 512 × 512, so small objects and small text in large photos are easy to miss.
- Scores are the detector's own and are not calibrated; the decoder can name a box that the detector found for something else.

## Licence and credit

Apache-2.0 for the weights (Hugging Face card) and for the Cactus engine. Made by Cactus Compute (https://cactuscompute.com/blog/mirage).

## Links

- Model card: https://huggingface.co/Cactus-Compute/mirage/tree/3d03cee88c0acbe4e71b94b567ab14e6e55f40c9
- Engine and Python package: https://github.com/cactus-compute/cactus, https://huggingface.co/Cactus-Compute/cactus

## How Arsenal runs it

Checkpoint: `Cactus-Compute/mirage@3d03cee88c0acbe4e71b94b567ab14e6e55f40c9`; exact files, sizes and SHA256 hashes are in `model.toml`. Get casts `mirage.safetensors` (FP32) to FP16, leaving out the training-only multi-token-prediction and naming heads (the maker's own export omits them too: 542 of 583 tensors, 51,256,946 parameters, about 103 MB), and copies four non-weight tables from `mirage.cact`: the tokenizer, the OCR character set and two permutation tables. The `.cact`'s quantized matrices are never read.

The maker publishes no source for the vision model; its engine ships as a compiled library with symbols. The network, heads, decoding policy and JSON assembly were reconstructed from that code, checked against the running engine, and then ported to MLX in Arsenal's native perception worker (`Workers/Perception/Sources/MLXMirage`). Norms and the residual streams' sums of squares run in float32, box picking and all coordinate maths on the CPU in float32, and the model's trained int8 rounding before its lane mixing is kept. See `log/001-port.md` for the reconstruction, the parity numbers and what was not checked.

Arsenal offers this model at FP16 only: its 16-bit weights are about 0.1 GB.
