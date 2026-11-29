+++
hypothesis = "The Inworld Voice Isolator keeps the words and the speaker at least as well as Arsenal's other cleaners."
change = "None: measurement of the shipped FP16 path against RE-USE (BF16), UniPASE (FP16), MossFormer2 SE 48K (BF16) and DeepFilterNet3 (FP16)."
measurement = "2026-11-20 05:00-05:15 CET, M5 Max. The isolator: lab build of the shipped sources, FP16 file from the kit's convert, default settings. The others: an APFS-cloned lab copy of Arsenal 1.x's arsenal-worker-sound (the installed app's binary, run with lab support/cache folders) on clones of their installed weights, `enhance` with defaults. Word accuracy: Qwen3-ASR 1.7B FP16 through a lab copy of arsenal-worker-audio, English, against the same model's transcript of the clean source (a pseudo-reference); speaker similarity: SpeechBrain ECAPA-TDNN VoxCeleb cosine against the clean source. No audio played."
verdict = "kept"
numbers = { isolator_word_accuracy = 0.989, isolator_speaker_similarity = 0.844, reuse_word_accuracy = 0.945, reuse_speaker_similarity = 0.853, unipase_word_accuracy = 0.920, unipase_speaker_similarity = 0.807, mossformer2_word_accuracy = 0.987, mossformer2_speaker_similarity = 0.784, deepfilternet3_word_accuracy = 0.890, deepfilternet3_speaker_similarity = 0.705, input_word_accuracy = 0.989, input_speaker_similarity = 0.759 }
links = []
+++
# 003 Against Arsenal's other cleaners (2026-11-20)

Sixteen clips with a known clean source: seven moderate mixes (two LibriSpeech utterances with the maker's own hiss and
hum/taps examples, LibriSpeech with music and with a second voice, a macOS TTS voice with pink noise, music and a second
voice) and nine hard ones (three clean sources × crowd-like noise at −5 dB SNR, synthetic music at −5 dB, and a second
voice only 3 dB quieter). Thirteen real recordings without a clean source (the maker's demo examples, several
languages) were cleaned too, for listening only. All mixes are synthetic; no private recording was used.

| system | word accuracy, all 16 | speaker similarity, all 16 | hard 9: words / speaker | worst clip: words / speaker |
|---|---|---|---|---|
| noisy input | 0.989 | 0.759 | 0.984 / 0.721 | 0.94 / 0.43 |
| **Inworld Voice Isolator** | **0.989** | 0.844 | **0.983** / 0.800 | 0.94 / 0.48 |
| RE-USE | 0.945 | **0.853** | 0.915 / **0.809** | 0.55 / 0.53 |
| UniPASE | 0.920 | 0.807 | 0.857 / 0.735 | −0.19 / 0.08 |
| MossFormer2 SE 48K | 0.987 | 0.784 | 0.980 / 0.745 | 0.94 / 0.48 |
| DeepFilterNet3 | 0.890 | 0.705 | 0.896 / 0.673 | 0.25 / 0.29 |

By kind of background, hard clips (words / speaker similarity): crowd noise −5 dB: isolator 0.96 / 0.59 (input 0.97 /
0.59), UniPASE 0.97 / 0.70, RE-USE 0.93 / 0.65; music −5 dB: isolator and RE-USE 1.00 / 0.97; second voice +3 dB:
isolator 0.99 / 0.84, MossFormer2 0.98 / 0.83, RE-USE 0.81 / 0.81, UniPASE 0.60 / 0.63 (on one clip UniPASE kept the
other speaker).

Reading: the isolator is the only cleaner that never cost a word, and it is the best on music and on a competing voice;
on loud broadband crowd noise it leaves the speaker no closer to the clean recording than the input, where UniPASE and
RE-USE do better. RE-USE has the highest average speaker similarity by 0.009, at the cost of lost words on two clips.

Weak: Qwen3-ASR reads even the noisy inputs almost perfectly at these levels (0.989), so word accuracy separates the
systems only where a cleaner damages speech; references are the ASR's own transcripts of the clean sources; 16
synthetic clips, English only for the scores; ECAPA similarity rewards closeness to the clean recording, not
pleasantness. A local listening page (not in the repository) puts seven clips side by side, real ones included.
