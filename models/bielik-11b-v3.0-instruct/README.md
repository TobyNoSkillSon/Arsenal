# Bielik 11B v3.0 Instruct

SpeakLeash's Polish-first chat model, made with ACK Cyfronet AGH: Mistral 7B v0.2's design depth-upscaled to
50 layers (11.2 billion parameters), trained on text in 32 European languages with Polish emphasis, then
instruction-tuned, aligned with DPO-Positive and tuned with GRPO. Apache-2.0.

Arsenal runs SpeakLeash's own MLX 8-bit release (`speakleash/Bielik-11B-v3.0-Instruct-MLX-8bit`, revision
`d58d509797388a5e17b150b4ba5699c1f31882a0`, affine int8 group 64, 11.87 GB) through the native chat worker
(mlx-swift-lm's Llama model). The 16-bit release is gated on Hugging Face and listed only as the source of record;
no runner serves it. The chat template is the vendor ChatML file; text only, no tools, images or JSON mode.

Context is 32,768 tokens; the default load is 8192. KV cache is about 0.2 MB per token (50 layers, 8 KV heads,
head dim 128, 16-bit).

## Agent usage notes

- Arsenal call: `arsenal_run(model:"bielik-11b-v3.0-instruct", operation:"chat", input:{"messages":[{"role":"user","content":"Jakie mamy pory roku?"}],"temperature":0})`, or OpenAI `POST /v1/chat/completions` with `model: "bielik-11b-v3.0-instruct"`.
- Polish language judge: ask in Polish, judge language only, and request JSON in the prompt (the worker has no JSON mode).
- Maker's settings: the card's widget uses temperature 0.2.

## Evidence

See `log/`. Parity of the 8-bit release against an independent implementation is in `log/001-intake.md`.
