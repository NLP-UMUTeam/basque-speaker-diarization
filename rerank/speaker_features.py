"""Portable acoustic embedding export; no diarization models loaded here."""
from pathlib import Path
from typing import Any
import numpy as np

def unit_vector(vector):
    norm=float(np.linalg.norm(vector))
    return vector/norm if norm > 0 else np.zeros_like(vector)

def write_speaker_embedding_sidecar(
    path: Path,
    rows: list[dict[str, Any]],
    uri: str,
    model_name: str,
) -> int:
    """Save vectors in diagnostic turn order without serializing them into JSON."""
    dimensions = {
        np.asarray(row["audio_embedding"]).size
        for row in rows
        if row.get("audio_embedding") is not None
    }
    if len(dimensions) > 1:
        raise ValueError(f"Inconsistent speaker embedding sizes: {dimensions}")
    dimension = dimensions.pop() if dimensions else 0
    embeddings = np.zeros((len(rows), dimension), dtype=np.float32)
    valid = np.zeros(len(rows), dtype=np.bool_)
    for index, row in enumerate(rows):
        vector = row.get("audio_embedding")
        if vector is None:
            continue
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if vector.size != dimension or not np.all(np.isfinite(vector)):
            continue
        normalized = unit_vector(vector)
        if np.any(normalized):
            embeddings[index] = normalized
            valid[index] = True

    ids = np.asarray([f"turn_{index:06d}" for index in range(len(rows))])
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            version=np.asarray(1, dtype=np.int32),
            uri=np.asarray(uri),
            speaker_embedding_model=np.asarray(model_name),
            turn_ids=ids,
            embeddings=embeddings,
            valid=valid,
        )
    temporary.replace(path)
    return int(valid.sum())
