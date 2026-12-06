# Initial diarization

`diarization.py` runs the base pyannote pipeline with an optional adapted
segmentation checkpoint:

```bash
python inference/diarization.py \
  --checkpoint models/pyannote/best.ckpt \
  --audio-dir dataset/test/audio \
  --output-dir results/baseline
```

The complete pipeline instead obtains this baseline within contextual reranking,
so segmentation is not run twice.
