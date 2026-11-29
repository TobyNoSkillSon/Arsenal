# Parity fixture

`parity-1s.safetensors`: the first second (48,000 samples, float32) of the maker's golden-fixture input
`tests/fixtures/offline_3s/input.wav` (github.com/inworld-ai/voice-isolator @ c73b3fa): LibriSpeech dev-clean
2277-149896-0032 (read by zinniz; LibriSpeech (c) 2014 Vassil Panayotov, CC BY 4.0) with generated hiss. With it, the
maker's PyTorch output for that second (inworld-voice-isolation 1.0.0, CPU float32): the whole voice, and every stage
(STFT, band tokens, the seven blocks, the decoder's raw output, the voice) at 64 fixed positions with its max |value|.
The audio and the arrays derived from it are CC BY 4.0.
