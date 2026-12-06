# Supervised learning and ensemble

- `prepare_memory.py`: convert reranking diagnostics and embeddings into speaker memories.
- `rerank_supervised_pipeline.py`: train, evaluate or predict with scores,
  embedding verification, reclustering and VBx.
- `ensemble_semantic_scores.py`: calibrate the acoustic gate and combine contextual
  and supervised decisions through union, consensus or the gate.
- `hybrid_context.py` and `memory_common.py`: shared feature/memory helpers.
- `vendor/vbx/`: official VBx backend and its license.

Run `--help` on each script for individual commands. The complete sequence is
already connected in `pipeline/run_pipeline.py`.

Model fitting and gate calibration use train only. Frozen inference rejects
training recording IDs and never selects thresholds with test references.
Reclustering and VBx are separate alternatives; the ensemble combines the
contextual expert and the supervised scores expert.
