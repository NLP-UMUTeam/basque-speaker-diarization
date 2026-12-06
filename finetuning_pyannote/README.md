# Pyannote adaptation

- `prepare_dataset.py`: normalize RTTM and prepare train/development lists.
- `prepare_protocol.py`: prepare the dataset while retaining the release UEM regions.
- `finetuning_pyannote.py`: fine-tune segmentation and export `checkpoints/best.ckpt`.

The pipeline can execute these steps:

```bash
python pipeline/run_pipeline.py finetune --config pipeline/config_train.json
```

Set training options under `segmentation_training` in the configuration. The
default initializer is the HiTZ RTVE segmentation checkpoint; a compatible local
checkpoint can be supplied with `pretrained_local_checkpoint`. Use `--help` on
the individual scripts for their full options.
