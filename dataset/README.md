# Dataset

Place the Basque diarization release here, or point `data_root` in the pipeline
configuration to its existing location:

```text
dataset/
├── train/
│   ├── audio/*.wav
│   ├── rttm/*_ref.rttm
│   └── all.uem
├── dev/
│   ├── audio/*.wav
│   ├── rttm/*_ref.rttm
│   └── all.uem
└── test/
    └── audio/*.wav
```

Use unique recording IDs across partitions. Supervised training requires at least
two train recordings. Test prediction uses audio only; references are needed only
for explicit evaluation. Corpus files are not included in this repository.
