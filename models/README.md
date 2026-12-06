# Models

Upload the trained files using this layout:

```text
models/
├── pyannote/
│   └── best.ckpt
├── whisper/
│   ├── config.json
│   ├── generation_config.json
│   ├── preprocessor_config.json
│   ├── tokenizer files ...
│   └── model.safetensors             # Or indexed weight shards
├── supervised/
│   ├── scores.json
│   ├── embeddings.json
│   ├── clustering.json
│   ├── plda.npz
│   └── training_manifest.json
└── ensemble/
    └── gate.json
```

- **pyannote:** the adapted segmentation checkpoint, compatible with the base
  `pyannote/speaker-diarization-3.1` pipeline.
- **Whisper:** the complete fine-tuned model directory, including its processor
  and tokenizer. A Hugging Face model ID can instead be set in the configuration.
- **Supervised:** copy the contents of the training output's `models/` directory.
  The default pipeline computes scores, embeddings, reclustering and VBx.
- **Ensemble:** use the gate calibrated for the exact `scores.json` supplied.
  The scripts verify the model hash; gates and score models are not interchangeable.

After training with `pipeline/config_train.json`, these are the source locations:

```text
results/training/segmentation/checkpoints/best.ckpt   # If segmentation was trained
results/training/supervised/train_fit/models/
results/training/ensemble/train_calibration/gate.json
```
