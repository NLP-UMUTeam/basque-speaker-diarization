#!/usr/bin/env python3
"""Build fixed memories from diagnostic JSONs emitted by rerank_pyannote_vad_optimized.py."""
import argparse
import json
import shutil
from pathlib import Path
from memory_common import digest_file, prepare_memory, write_json


def validate_embedding_sidecar(path: Path, bank: dict) -> dict:
    """Check that a compact embedding sidecar belongs to this frozen memory."""
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        if not {'turn_ids', 'embeddings', 'valid'} <= set(data.files):
            raise ValueError(f'{path}: expected turn_ids, embeddings and valid arrays')
        if 'version' in data and int(data['version']) != 1:
            raise ValueError(f'{path}: unsupported embedding sidecar version')
        if 'uri' in data and str(data['uri']) != bank['uri']:
            raise ValueError(f'{path}: URI does not match memory')
        turn_ids = data['turn_ids']
        embeddings = data['embeddings']
        valid = data['valid']
        model = str(data['speaker_embedding_model']) if 'speaker_embedding_model' in data else None
    expected = [turn['id'] for turn in bank['turns']]
    actual = [str(turn_id) for turn_id in turn_ids]
    if len(actual) != len(expected) or len(set(actual)) != len(actual) or set(actual) != set(expected):
        raise ValueError(f'{path}: turn_ids do not match memory turns')
    if embeddings.ndim != 2 or embeddings.shape[0] != len(expected):
        raise ValueError(f'{path}: invalid embeddings shape {embeddings.shape}')
    if valid.shape != (len(expected),) or valid.dtype.kind != 'b':
        raise ValueError(f'{path}: valid must be a boolean array of length {len(expected)}')
    if not np.issubdtype(embeddings.dtype, np.floating) or not np.all(np.isfinite(embeddings)):
        raise ValueError(f'{path}: embeddings must be finite floating-point vectors')
    norms = np.linalg.norm(embeddings, axis=1)
    if np.any(valid & ~np.isclose(norms, 1.0, atol=1e-3)):
        raise ValueError(f'{path}: valid embeddings must have unit norm')
    if np.any(~valid & (norms > 1e-6)):
        raise ValueError(f'{path}: invalid embeddings must be zero vectors')
    return {'embedding_dimensions': int(embeddings.shape[1]),
            'valid_embeddings': int(np.count_nonzero(valid)),
            'speaker_embedding_model': model}


def sidecar_path(path: Path) -> Path:
    return path.with_name(path.stem + '_speaker_embeddings.npz')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prediction-dir', type=Path, required=True)
    p.add_argument('--memory-dir', type=Path, required=True)
    p.add_argument('--audio-dir', type=Path, help='Override original audio location by file basename')
    p.add_argument('--copy-embeddings', action='store_true',
                   help='Validate and copy speaker embedding sidecars beside prepared memories')
    p.add_argument('--embeddings-dir', type=Path,
                   help='Source root for embedding sidecars (default: prediction-dir)')
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    if a.prediction_dir.resolve() == a.memory_dir.resolve():
        p.error('Use a separate memory directory')
    if a.embeddings_dir and not a.copy_embeddings:
        p.error('--embeddings-dir requires --copy-embeddings')
    count = 0
    for path in sorted(a.prediction_dir.rglob('*.json')):
        payload = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(payload, dict) or not all(k in payload for k in ('segments', 'audio', 'uri')):
            continue
        destination = a.memory_dir / path.relative_to(a.prediction_dir).with_suffix('.memory.json')
        if destination.exists() and not a.overwrite:
            raise FileExistsError(f'{destination}: use --overwrite')
        audio = Path(payload['audio'])
        if a.audio_dir:
            audio = a.audio_dir / audio.name
        bank = prepare_memory(payload, audio)
        bank['source_json'] = str(path.resolve())
        unknown_profiles = sum(turn['independent_profile'] is None for turn in bank['turns'])
        if unknown_profiles:
            print(f'WARNING: {path}: {unknown_profiles} turns have unknown independent_profile; '
                  'recreate diagnostics with the updated reranker for this safeguard', flush=True)
        if a.copy_embeddings:
            relative = path.relative_to(a.prediction_dir)
            source = sidecar_path((a.embeddings_dir or a.prediction_dir) / relative)
            if not source.is_file():
                raise FileNotFoundError(f'{source}: speaker embedding sidecar is missing')
            metadata = validate_embedding_sidecar(source, bank)
            diagnostic_model = payload.get('speaker_embedding_model')
            if metadata['speaker_embedding_model'] and diagnostic_model and metadata['speaker_embedding_model'] != diagnostic_model:
                raise ValueError(f'{source}: speaker embedding model differs from diagnostic JSON')
            copied = destination.with_name(f'{bank["uri"]}_speaker_embeddings.npz')
            if copied.exists() and not a.overwrite:
                raise FileExistsError(f'{copied}: use --overwrite')
            copied.parent.mkdir(parents=True, exist_ok=True)
            temporary = copied.with_suffix(copied.suffix + '.tmp')
            try:
                shutil.copyfile(source, temporary)
                temporary.replace(copied)
            finally:
                temporary.unlink(missing_ok=True)
            bank['speaker_embeddings_sidecar'] = copied.name
            bank['speaker_embeddings_sha256'] = digest_file(copied)
            bank.update(metadata)
            bank['speaker_embedding_model'] = metadata['speaker_embedding_model'] or diagnostic_model
        write_json(destination, bank)
        count += 1
        print(f'{destination}: {len(bank["turns"])} turns; {sum(bool(r["transcript"]) for r in bank["turns"])} with text', flush=True)
    if not count:
        raise RuntimeError('No compatible reranking diagnostic JSONs found')


if __name__ == '__main__':
    main()
