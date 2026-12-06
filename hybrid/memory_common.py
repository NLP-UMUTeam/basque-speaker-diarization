"""Convert diagnostic turns into frozen speaker memories; no generative model."""

from __future__ import annotations

import hashlib, json, math

from pathlib import Path

VERSION = 1

def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)

def margin(row):
    scores = row['audio_scores']
    base = row['baseline_speaker']
    return scores[base] - max((v for k, v in scores.items() if k != base), default=0.)

def prepare_memory(payload, audio):
    if not payload.get('segments'):
        raise ValueError('No segments in diagnostic JSON')
    rows = []
    speakers = {str(r['baseline_speaker']) for r in payload['segments']}
    for i, source in enumerate(payload['segments']):
        start, end = float(source['start']), float(source['end'])
        scores = {str(k): float(v) for k, v in source['audio_scores'].items()}
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise ValueError(f'Invalid interval {i}')
        if set(scores) != speakers or any(not math.isfinite(v) or not 0 <= v <= 1 for v in scores.values()):
            raise ValueError(f'Invalid acoustic scores at segment {i}')
        rows.append(dict(id=f'turn_{i:06d}', start=start, end=end, duration=end-start,
                         baseline_speaker=str(source['baseline_speaker']),
                         transcript=str(source.get('transcript', '')),
                         audio_scores=scores, overlap=bool(source.get('overlap', False)),
                         ambiguous=bool(source.get('ambiguous', False)),
                         independent_profile=source.get('independent_profile')))
        # Preserve diagnostics for inspection; the hybrid model rebuilds its own
        # causal context from acoustic anchors and does not trust fused memories.
        for key in ('semantic_scores','temporal_scores','fusion_scores'):
            if key in source:
                rows[-1][key]=source[key]
    rows.sort(key=lambda r: (r['start'], r['end'], r['id']))
    # Independently mark overlaps; protect both tracks even if source flag is wrong.
    for i, row in enumerate(rows):
        for other in rows[i+1:]:
            if other['start'] >= row['end']:
                break
            if row['baseline_speaker'] != other['baseline_speaker']:
                row['overlap'] = other['overlap'] = True
    uri = str(payload['uri'])
    if not uri or any(c.isspace() for c in uri):
        raise ValueError('RTTM URI must be nonempty and contain no whitespace')
    if any(not s or any(c.isspace() for c in s) for s in speakers):
        raise ValueError('Speaker labels must be nonempty and contain no whitespace')
    return dict(version=VERSION, uri=uri, audio=str(Path(audio).resolve()),
                audio_sha256=digest_file(audio), speakers=sorted(speakers), turns=rows,
                source_baseline=payload.get('base_pipeline'),
                source_checkpoint=payload.get('checkpoint'),
                asr_model=payload.get('asr_model'),semantic_model=payload.get('semantic_model'))
