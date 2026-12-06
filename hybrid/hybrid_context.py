"""Gold-free, causal acoustic anchors and text context for hybrid reranking."""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import re
from pathlib import Path

import numpy as np

CONTEXT_STAGES = ('scores_temporal', 'scores_semantic', 'hybrid')
COLUMNS = ('semantic_score', 'semantic_available', 'semantic_count', 'semantic_seconds',
           'temporal_score', 'temporal_available', 'gap_seconds')
SEMANTIC_FEATURES = (
    'semantic_score', 'semantic_gain_vs_baseline', 'semantic_gain_vs_best_other',
    'semantic_available', 'baseline_semantic_available', 'log_semantic_anchor_count',
    'log_semantic_anchor_seconds', 'log_query_word_count', 'acoustic_x_semantic_gain',
)
TEMPORAL_FEATURES = (
    'temporal_score', 'temporal_gain_vs_baseline', 'temporal_available',
    'baseline_temporal_available', 'log_gap_seconds',
)
DEFAULT_CONFIG = dict(anchor_margin=.12, min_anchor_seconds=1., max_anchor_seconds=20.,
                      min_words=3, semantic_ema=.85, temporal_tau=15.)


def text_hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def words(text):
    return re.findall(r'[^\W_]+', text, flags=re.UNICODE)


def context_identity(bank):
    meta = bank.get('hybrid_context')
    if not isinstance(meta, dict) or meta.get('version') != 1 or meta.get('recipe') != 'causal_acoustic_anchors_v1' or meta.get('columns') != list(COLUMNS):
        raise ValueError('Missing/unsupported hybrid context; run prepare_hybrid_memory.py first')
    return {key:meta.get(key) for key in ('recipe','columns','config','semantic_model','semantic_dimensions','asr_model')}


def build_context(bank, embeddings, valid, *, semantic_model, asr_model=None, config=None):
    config = dict(DEFAULT_CONFIG, **(config or {}))
    if (not all(math.isfinite(float(v)) for v in config.values())
            or not 0 <= config['semantic_ema'] < 1 or config['temporal_tau'] <= 0
            or not 0 <= config['anchor_margin'] <= 1 or config['min_words'] < 1
            or not 0 < config['min_anchor_seconds'] <= config['max_anchor_seconds']):
        raise ValueError('Invalid hybrid context configuration')
    # Caller aligns vectors with bank['turns']; sorting must preserve that mapping.
    source = bank['turns']
    embeddings = np.asarray(embeddings)
    valid = np.asarray(valid)
    if (embeddings.ndim != 2 or embeddings.shape[0] != len(source) or valid.shape != (len(source),)
            or valid.dtype.kind != 'b' or not np.isfinite(embeddings).all()):
        raise ValueError('Invalid text embeddings/mask')
    norms = np.linalg.norm(embeddings, axis=1)
    if np.any(valid & ~np.isclose(norms,1.,atol=1e-3)) or np.any(~valid & (norms > 1e-6)):
        raise ValueError('Text vectors must be unit-normalized, or zero when invalid')
    ordered = sorted(range(len(source)), key=lambda i:(source[i]['start'],source[i]['end'],source[i]['id']))
    protected = {i for i,r in enumerate(source) if r.get('overlap',False)}
    for pos,i in enumerate(ordered):
        for j in ordered[pos+1:]:
            if source[j]['start'] >= source[i]['end']-1e-7:
                break
            protected.update((i,j))
    centers, counts, seconds, last = {}, {}, {}, {}
    pending = []
    query_count = anchor_count = 0
    for i in ordered:
        row = source[i]
        # Anchors enter memory only once their WHOLE interval has ended.
        while pending and pending[0][0] <= row['start']+1e-9:
            end, _, j = heapq.heappop(pending)
            anchor = source[j]
            speaker = anchor['baseline_speaker']
            last[speaker] = max(end,last.get(speaker,end))
            if valid[j] and len(words(anchor.get('transcript',''))) >= config['min_words']:
                vector = embeddings[j]
                vector = (config['semantic_ema']*centers[speaker] + (1-config['semantic_ema'])*vector
                          if speaker in centers else vector.copy())
                norm = np.linalg.norm(vector)
                if norm > 1e-8:
                    centers[speaker] = vector/norm
                    counts[speaker] = counts.get(speaker,0)+1
                    seconds[speaker] = seconds.get(speaker,0.)+anchor['duration']
        word_count = len(words(row.get('transcript','')))
        query_available = bool(valid[i] and i not in protected and word_count >= config['min_words'])
        query_count += query_available
        context = {}
        for speaker in bank['speakers']:
            available = query_available and speaker in centers
            semantic = float(np.clip((1+np.dot(embeddings[i],centers[speaker]))/2,0,1)) if available else .5
            temporal_available = speaker in last
            gap = max(0.,row['start']-last[speaker]) if temporal_available else 0.
            temporal = .5+.5*math.exp(-gap/config['temporal_tau']) if temporal_available else .5
            context[speaker] = [round(semantic,7), bool(available), counts.get(speaker,0),
                                round(seconds.get(speaker,0.),6), round(temporal,7), bool(temporal_available), round(gap,6)]
        row['hybrid_context'] = dict(query_available=query_available, word_count=word_count, candidates=context)
        base = row['baseline_speaker']
        scores = row['audio_scores']
        margin = scores[base]-max((v for s,v in scores.items() if s != base), default=0.)
        # No gold, no legacy fused scores, and no new hybrid decisions enter memory.
        if (i not in protected and row.get('independent_profile') is True
                and config['min_anchor_seconds'] <= row['duration'] <= config['max_anchor_seconds']
                and margin >= config['anchor_margin']
                and not (scores[base] == 1. and all(v == 0. for s,v in scores.items() if s != base))):
            heapq.heappush(pending,(row['end'],row['id'],i))
            anchor_count += 1
    bank['hybrid_context'] = dict(version=1, recipe='causal_acoustic_anchors_v1', columns=list(COLUMNS),
        config=config, semantic_model=semantic_model, semantic_dimensions=int(embeddings.shape[1]),
        asr_model=asr_model, query_turns=query_count, acoustic_anchor_turns=anchor_count,
        text_sha256=text_hash(json.dumps([(r['id'],r.get('transcript','')) for r in source],ensure_ascii=False)))
    return bank


def validate_context(bank):
    identity = context_identity(bank)
    actual=text_hash(json.dumps([(r['id'],r.get('transcript','')) for r in bank['turns']],ensure_ascii=False))
    if bank['hybrid_context'].get('text_sha256') != actual:
        raise ValueError('Transcripts changed after hybrid context preparation; rebuild memories')
    for row in bank['turns']:
        ctx = row.get('hybrid_context',{})
        if set(ctx.get('candidates',{})) != set(bank['speakers']):
            raise ValueError(f'{row["id"]}: hybrid candidates do not match acoustic speakers')
        if not isinstance(ctx.get('query_available'), bool) or not isinstance(ctx.get('word_count'),int) or ctx['word_count'] < 0:
            raise ValueError('Invalid hybrid query metadata')
        for value in ctx['candidates'].values():
            if (not isinstance(value,list) or len(value) != len(COLUMNS)
                    or not all(isinstance(v,(int,float,bool)) and math.isfinite(v) for v in value)
                    or not 0 <= value[0] <= 1 or not 0 <= value[4] <= 1
                    or not isinstance(value[1],bool) or not isinstance(value[5],bool)
                    or any(value[k] < 0 for k in (2,3,6))):
                raise ValueError('Invalid hybrid context values')
    return identity


def extra_features(row, speaker, stage):
    data = row['hybrid_context']
    candidates = data['candidates']
    base = row['baseline_speaker']
    sem, available, count, seconds, temporal, temporal_available, gap = candidates[speaker]
    bsem, bavail, _, _, btemporal, btavail, _ = candidates[base]
    output = []
    if stage in ('scores_semantic','hybrid'):
        others = [v[0] for s,v in candidates.items() if s != speaker and v[1]]
        difference = sem-bsem if available and bavail else 0.
        output += [sem if available else .5, difference,
                   sem-max(others) if available and others else 0., float(available),float(bavail),
                   math.log1p(count),math.log1p(seconds),math.log1p(data['word_count']),
                   (row['audio_scores'][speaker]-row['audio_scores'][base])*difference]
    if stage in ('scores_temporal','hybrid'):
        output += [temporal, temporal-btemporal if temporal_available and btavail else 0.,
                   float(temporal_available),float(btavail),math.log1p(min(gap,3600.))]
    return output


def context_support(row, candidates, stage, minimum=2):
    data = row['hybrid_context']
    values = data['candidates']
    if stage in ('scores_semantic','hybrid'):
        allowed = [bool(data['query_available'] and values[s][1] and values[s][2] >= minimum) for s in candidates]
    else:
        allowed = [bool(values[s][5]) for s in candidates]
    ready = allowed[0] and any(allowed[1:])
    allowed[0] = True  # always retain the original baseline as an option
    return bool(ready), allowed


def save_text_sidecar(path, uri, ids, texts, embeddings, valid, model):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, version=1, uri=uri, turn_ids=np.asarray(ids),
                            text_sha256=np.asarray([text_hash(text) for text in texts]),
                            embeddings=np.asarray(embeddings,dtype=np.float32), valid=np.asarray(valid,dtype=bool),
                            semantic_model=np.asarray(model))
    temporary.replace(path)


def load_text_sidecar(path, bank, expected_model=None):
    with np.load(path,allow_pickle=False) as archive:
        if int(archive['version']) != 1 or str(archive['uri']) != bank['uri']:
            raise ValueError('Text sidecar version/URI mismatch')
        ids = [str(v) for v in archive['turn_ids']]
        if len(set(ids)) != len(ids) or set(ids) != {r['id'] for r in bank['turns']}:
            raise ValueError('Text sidecar turn IDs mismatch')
        lookup = {key:i for i,key in enumerate(ids)}
        indices = [lookup[r['id']] for r in bank['turns']]
        hashes = archive['text_sha256'][indices]
        if list(hashes) != [text_hash(r.get('transcript','')) for r in bank['turns']]:
            raise ValueError('Text sidecar belongs to different transcripts')
        model = str(archive['semantic_model'])
        if expected_model and model != expected_model:
            raise ValueError(f'Text model mismatch: {model} vs {expected_model}')
        return archive['embeddings'][indices].copy(), archive['valid'][indices].copy(), model
