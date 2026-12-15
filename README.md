# Contextual Reranking and Ensemble Learning for Basque Speaker Diarization

<p align="center">
  <img src="./euskorpora.png" alt="Euskorpora" height="68" align="middle">
  &emsp;
  <img src="./logo_umuteam.png" alt="UMUTeam, Universidad de Murcia" height="80" align="middle">
  &emsp;
  <img src="./logo_tecnomod.png" alt="TECNOMOD" height="56" align="middle">
  &emsp;
</p>

This repository contains the training, inference, reranking and evaluation scripts
for the Basque speaker diarization project. The approach combines adapted pyannote
segmentation, acoustic speaker profiles, contextual reranking, supervised learning
and ensemble decisions. Whisper and LaBSE provide textual evidence for reranking.

<p align="center">
  <img src="./diarization-architecture_v1.png" alt="" width="60%">
  <br>
  <em>System architecture for Basque speaker diarization and transcription.</em>
</p>


## Repository structure

```text
.
├── README.md
├── requirements.txt
├── requirements_supervised.txt
├── dataset/                   # Train, dev and test audio/annotations
├── finetuning_pyannote/       # Dataset preparation and segmentation adaptation
├── inference/                # Initial pyannote diarization
├── rerank/                   # Acoustic, semantic and temporal reranking
├── hybrid/                   # Supervised experts, reclustering, VBx and ensemble
├── evaluation/               # Challenge DER/JER scoring
├── models/
│   ├── pyannote/              # Fine-tuned segmentation checkpoint
│   ├── whisper/               # Fine-tuned Whisper model and processor
│   ├── supervised/            # Trained acoustic experts and clustering/PLDA
│   └── ensemble/              # Calibrated decision gate
├── pipeline/                 # All modules in one pipeline
└── results/                  # Predictions and evaluation results
```

## Installation

Use Python 3.11 in your speech-processing environment:

```bash
pip install -r requirements.txt
```

For supervised reranking and fusion with precomputed features, only
`requirements_supervised.txt` is needed. Set `HF_TOKEN` in your environment when
accessing gated Hugging Face models.

## Data and models

Place the dataset under `dataset/`, or change `data_root` in
`pipeline/config.json` to your release directory. The existing supervised model
bundle and its matching ensemble gate are included in `models/`. Add the pyannote
checkpoint and the fine-tuned Whisper directory following
[the model layout](models/README.md).

The default configuration reads:

```text
models/pyannote/best.ckpt
models/whisper/
models/supervised/
models/ensemble/gate.json
```

## Diarize one audio file

After adding the pyannote and Whisper models:

```bash
python pipeline/run_pipeline.py predict --audio /path/to/meeting.wav
```

The command runs the complete diarization, contextual reranking, supervised and
ensemble pipeline for that WAV. It needs no dataset/test directory or reference
RTTM. The final output is `results/meeting/final/single_predict/meeting.rttm`.
Use a recording filename without spaces; spaces in parent directories are allowed.

Choose a different output directory or resume an interrupted run:

```bash
python pipeline/run_pipeline.py predict --audio /path/to/meeting.wav \
  --output-dir results/my_meeting

python pipeline/run_pipeline.py predict --audio /path/to/meeting.wav \
  --output-dir results/my_meeting --resume
```

For GPU selection, prefix the command with `CUDA_VISIBLE_DEVICES=4` or the GPU
assigned to your session. The final RTTM path is printed when processing finishes.

## Run a dataset partition

After setting the dataset path and adding your models:

```bash
CUDA_VISIBLE_DEVICES=4 python pipeline/run_pipeline.py predict
```

This executes pyannote diarization, contextual reranking, memory preparation,
frozen supervised experts and ensemble fusion. Final test RTTMs are written to
`results/run/final/test_predict/`. No test references are needed for prediction.

Useful options:

```bash
# Display the commands without loading models.
python pipeline/run_pipeline.py predict --plan

# Continue an interrupted pipeline, reusing completed stages.
python pipeline/run_pipeline.py predict --resume

# Evaluate dev with the same frozen models.
python pipeline/run_pipeline.py evaluate --split dev --resume
```

The default final output is `ensemble_union`. Set `ensemble.final_stage` in
`pipeline/config.json` to choose `ensemble_consensus` or `ensemble_gated`.
Reclustering and VBx are also exported as separate alternatives.

## Train the supervised experts and ensemble

`pipeline/config_train.json` creates new models using train references:

```bash
# Train experts and calibrate the gate.
python pipeline/run_pipeline.py fit --config pipeline/config_train.json

# Or train, evaluate dev and predict test in one execution.
python pipeline/run_pipeline.py run --config pipeline/config_train.json
```

Outputs are stored under `results/training/`. Copy the trained bundles to
`models/supervised/` and `models/ensemble/` to distribute them with the project.
Set `segmentation_training.enabled` to `true` in the training configuration to
also prepare the data and fine-tune pyannote at the start. Individual scripts
remain available in their respective folders.

## Evaluation and results

The challenge organizers reported **31.46% DER** and **66.67% JER** on the twelve
test recordings. 

The supervised scripts report internal DER. For challenge DER/JER, use
[evaluation/evaluate_diarization.py](evaluation/evaluate_diarization.py) with the
official toolkit and Perl, as described in [evaluation/README.md](evaluation/README.md).

## Acknowledgments

We also thank Euskorpora for organizing the Basque Speaker Diarization Challenge, making the corpus available and evaluating our submission.



