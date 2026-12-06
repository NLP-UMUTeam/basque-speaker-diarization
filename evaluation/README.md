# Diarization evaluation

`evaluate_diarization.py` uses the official challenge toolkit for DER and JER:

```bash
git clone https://github.com/euskorpora/diarization-challenge.git
pip install -r diarization-challenge/requirements.txt

python evaluation/evaluate_diarization.py \
  --hyp-dir results/run/final/test_predict \
  --ref-dir dataset/test/rttm \
  --uem dataset/test/all.uem \
  --challenge-repo diarization-challenge \
  --output-dir results/test_evaluation
```

Perl is required. Official scoring uses a 0.25-second collar and includes overlap.
The internal DER reported by supervised/ensemble scripts uses a different
protocol; report the two separately.

The pipeline also supports official scoring for evaluated partitions through
`official_scoring.enabled` and `official_scoring.toolkit` in its configuration.
