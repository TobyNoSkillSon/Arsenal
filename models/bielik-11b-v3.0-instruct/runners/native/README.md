# Native text runner

`Workers/Chat` → the chat family in the combined native worker, ArsenalWire v1, existing family pins unchanged.
MLXLLM's Llama model loads SpeakLeash's MLX affine int8 group-64 safetensors directly; `ChatConfiguration`
admits only Bielik 11B v3.0's exact dimensions (50 layers, 4096 hidden, 8 KV heads, vocab 32,128).
Streamed text, system/user/assistant roles, temperature/top-p/seed/max_tokens/stop and token counts are supported.
