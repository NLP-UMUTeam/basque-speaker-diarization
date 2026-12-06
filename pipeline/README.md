# Complete pipeline

Pass a single WAV file through all inference modules:

```bash
python pipeline/run_pipeline.py predict --audio /path/to/meeting.wav
```

This uses the model paths in `config.json`, without accessing the dataset root.
The output directory defaults to `results/meeting`; `--output-dir` overrides it.
The final RTTM is under `final/single_predict/` within that output directory.
Only the selected file is processed, even if its parent directory has other WAVs.

Or run a dataset partition with the files supplied in `models/`:

```bash
python pipeline/run_pipeline.py predict
```

Edit `config.json` to set the dataset path, model paths and final fusion rule.
Paths are relative to the configuration file. `--plan` prints the commands;
`--resume` reuses verified completed stages after an interruption.

Commands:

| Command | Purpose |
|---|---|
| `predict` | Diarization, contextual reranking, supervised experts and fusion on test. |
| `evaluate --split dev` | Frozen inference with development scoring. |
| `fit --config pipeline/config_train.json` | Train supervised experts and calibrate the gate on train. |
| `run --config pipeline/config_train.json` | Fit, evaluate dev and predict test. |
| `prepare --config pipeline/config_train.json` | Prepare the pyannote training protocol. |
| `finetune --config pipeline/config_train.json` | Prepare data and fine-tune segmentation. |

The remaining Python files in this directory implement configuration, stage order,
resumption and RTTM export. They do not need to be called directly.

For precomputed diagnostics/memories, add `inputs.features` and `inputs.memories`
maps with `train`, `dev` or `test` paths to your config. Semantic diagnostics and
memories must share the same baseline segments and speaker IDs.

Resume operates on complete stages. A failed stage restarts in a new attempt
directory and retains its previous partial files. To resume an actual pyannote
optimizer checkpoint, use the trainer's `--resume-from` option directly.

Use a new `work_dir` when changing the configuration or code. Existing model
folders are read as frozen inputs during prediction; they are not overwritten.
