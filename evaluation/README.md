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

## Blind A/B comparison

Generate both systems using the same prompt set, then prepare a shuffled,
balanced-order comparison:

```powershell
py -m evaluation.ab create --manifest-a evaluation_runs\A\manifest.csv --manifest-b evaluation_runs\B\manifest.csv --output-dir evaluation_runs\ab_study --seed 42
```

Share only `study.html` and its `audio` folder with listeners. Keep
`answer_key.csv` private until ratings are collected. The page downloads each
listener's responses as `ab_ratings.csv`.

Summarize one combined response CSV against the private key:

```powershell
py -m evaluation.ab summarize --responses evaluation_runs\ab_ratings.csv --answer-key evaluation_runs\ab_study\answer_key.csv
```

The summary reports pairwise preference share (ties count as half a preference)
and mean dimension scores. Missing scores are excluded from that dimension's
mean; unanswered preferences are excluded from pairwise totals.
