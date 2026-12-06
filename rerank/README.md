# Contextual reranking

`rerank.py` combines acoustic similarity, LaBSE semantic evidence and temporal
context to refine ambiguous speaker assignments while retaining segment boundaries.
It also runs the initial pyannote diarization and optional Silero VAD/Whisper ASR.

Outputs include baseline/final RTTM, diagnostic JSON/CSV, ASR JSON and an acoustic
embedding NPZ sidecar. `speaker_features.py` writes that sidecar in the turn order
required by the supervised modules.

```bash
python rerank/rerank.py \
  --checkpoint models/pyannote/best.ckpt \
  --asr-model models/whisper \
  --audio-dir dataset/test/audio \
  --output-dir results/rerank_test
```

Use `--skip-asr --disable-semantic-memory` for acoustic-only feature extraction.
