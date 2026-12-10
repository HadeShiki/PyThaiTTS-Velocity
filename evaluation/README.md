# Thai TTS listening evaluation

The starter set contains short, hand-written prompts covering tones, phrasing,
questions, emphasis, code-switching, normalization, casual speech, and longer
utterances. It is a regression set, not a representative Thai speech corpus.

Generate one anonymous system at a time. To compare checkpoints, keep the model
paths private and assign each checkpoint an anonymous label:

```powershell
py -m evaluation.run --model fastthaig2p --system A --output-dir evaluation_runs
py -m evaluation.run --model fastthaig2p --model-path models\candidate.onnx --voicepack-path models\voice.npy --config-path models\config.json --system B --output-dir evaluation_runs
```

Keep the mapping from anonymous system labels to model versions private while
listeners rate the audio. Give listeners the prompts and audio in a shuffled
order. Use the same prompts, playback setup, and listener instructions for
each system. Do not compare ratings collected under different conditions.

Each system folder contains a WAV manifest and a `ratings_template.csv`.
Listeners should score each dimension from 1 (poor) to 5 (excellent):

- `naturalness`: does it sound like fluent, spontaneous Thai speech?
- `pronunciation`: are words, syllables, and tones clear and correct?
- `prosody`: are phrasing, pauses, emphasis, and intonation appropriate?
- `notes`: describe the specific issue; avoid entering personal information.

Collect completed rating files into one CSV with the same header, then run:

```powershell
py -m evaluation.report evaluation_runs\ratings.csv
```

The report groups mean scores and rating counts by anonymous system and prompt
category. Keep the per-prompt ratings and notes; category averages alone can
hide a systematic pronunciation or prosody failure.

Fine-tuning should wait until the baseline has been listened to and the failure
patterns are clear. Training audio must be appropriately licensed and recorded
with speaker consent.
