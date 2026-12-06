#!/usr/bin/env python3
"""Train acoustic/contextual rerankers, evaluate frozen models, or run cross-validation.

Python >= 3.9. See README_supervised.md for data contracts and commands.
Gold is kept outside feature extraction. The train command calibrates on train
only. Evaluate with --models-dir scores frozen models without fitting on dev.
Evaluate without --models-dir retains nested leave-one-recording-out evaluation.
The interval scorer uses UEM, pyannote-style collar, optional overlap exclusion,
and a fresh one-to-one Hungarian mapping for each final system.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from hybrid_context import (CONTEXT_STAGES, SEMANTIC_FEATURES, TEMPORAL_FEATURES,
                            context_identity, context_support, extra_features, validate_context)

SCHEMA = 1
STAGES = ('baseline', 'scores', 'embeddings', 'recluster', 'vbx')
AVAILABLE_STAGES = STAGES + CONTEXT_STAGES
SUPERVISED_STAGES = ('scores', 'embeddings') + CONTEXT_STAGES
SCORE_FEATURES = (
    'candidate_score', 'baseline_score', 'candidate_minus_baseline',
    'candidate_minus_best', 'candidate_minus_best_other', 'top1_top2_gap',
    'baseline_margin', 'candidate_rank_fraction', 'is_baseline', 'is_top1',
    'log_duration', 'under_2s', 'candidate_gain_x_log_duration',
    'log_num_speakers', 'score_mean', 'score_std',
    'log_candidate_profile_turns', 'log_candidate_profile_seconds',
    'candidate_score_dispersion', 'profile_independence_known', 'profile_independent',
)
EMBED_FEATURES = (
    'centroid_cosine', 'reference_mean_cosine', 'reference_min_cosine',
    'reference_max_cosine', 'reference_std_cosine', 'reference_consistency',
    'log_reference_count', 'log_reference_seconds', 'embedding_gain_vs_baseline',
    'baseline_centroid_cosine',
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def save_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def save_reranker_bundle(path, model, policy, args, embedding_identity=None):
    bundle=dict(model=model,policy=policy,parameters=inference_parameters(args),embedding_identity=embedding_identity)
    if model['stage'] in CONTEXT_STAGES:
        bundle['acoustic_fallback_sha256']=sha256(Path(path).parent/'scores.json')
    save_json(path,bundle)


def merge_intervals(intervals):
    out = []
    for a, b in sorted(intervals):
        if a >= b:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([float(a), float(b)])
    return out


def subtract_intervals(regions, excluded):
    excluded = merge_intervals(excluded)
    out = []
    for a, b in merge_intervals(regions):
        cursor = a
        for x, y in excluded:
            if y <= cursor:
                continue
            if x >= b:
                break
            if x > cursor:
                out.append([cursor, min(x, b)])
            cursor = max(cursor, y)
            if cursor >= b:
                break
        if cursor < b:
            out.append([cursor, b])
    return out


def clip_segments(segments, regions):
    out = []
    for start, end, speaker in segments:
        for a, b in regions:
            if b <= start:
                continue
            if a >= end:
                break
            if max(start, a) < min(end, b):
                out.append((max(start, a), min(end, b), speaker))
    return out


def union_speaker_segments(segments):
    grouped = defaultdict(list)
    for a, b, label in segments:
        grouped[label].append((a, b))
    return sorted((a, b, label) for label, values in grouped.items()
                  for a, b in merge_intervals(values))


class Timeline:
    def __init__(self, segments):
        events = defaultdict(Counter)
        for start, end, speaker in segments:
            events[start][speaker] += 1
            events[end][speaker] -= 1
        self.atoms = []
        active, previous = Counter(), None
        for time in sorted(events):
            if previous is not None and active and time > previous:
                self.atoms.append((previous, time, tuple(sorted(active))))
            active.update(events[time])
            active = Counter({k:v for k,v in active.items() if v > 0})
            previous = time
        self.starts = [a for a, _, _ in self.atoms]
        self.ends = [b for _, b, _ in self.atoms]
        self.speakers = sorted({s for _, _, labels in self.atoms for s in labels})

    def stats(self, start, end):
        mono, cooc = defaultdict(float), defaultdict(float)
        for a, b, speakers in self.atoms[bisect_right(self.ends, start):bisect_left(self.starts, end)]:
            seconds = min(b, end) - max(a, start)
            if len(speakers) == 1:
                mono[speakers[0]] += seconds
            for speaker in speakers:
                cooc[speaker] += seconds
        dominant = max(mono, key=lambda s: (mono[s], s)) if mono else None
        single = sum(mono.values())
        return dict(mono=dict(mono), cooc=dict(cooc), single=single,
                    dominant=dominant, purity=mono[dominant]/single if dominant else 0.)


def read_rttm(path, uri):
    rows = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        parts = line.split()
        if len(parts) < 8 or parts[0] != 'SPEAKER':
            raise ValueError(f'{path}: invalid RTTM row {line!r}')
        if parts[1] != uri:
            continue  # a combined RTTM is supported
        start, duration = float(parts[3]), float(parts[4])
        if not math.isfinite(start + duration) or start < 0 or duration <= 0:
            raise ValueError(f'{path}: invalid RTTM interval')
        rows.append((start, start + duration, parts[7]))
    if not rows:
        raise ValueError(f'{path}: no SPEAKER entries for {uri}')
    return rows


def find_reference(directory, uri):
    found = [p for name in (uri + '_ref.rttm', uri + '.rttm') for p in Path(directory).rglob(name)]
    if len(found) != 1:
        raise ValueError(f'{uri}: expected one gold RTTM, found {len(found)} under {directory}')
    return found[0]


def read_uem(path):
    result = defaultdict(list)
    if path:
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            uri, channel, start, end = line.split()
            a, b = float(start), float(end)
            if not math.isfinite(a+b) or a < 0 or a >= b:
                raise ValueError(f'Invalid UEM row: {line}')
            result[uri].append((a, b))
    return {k:merge_intervals(v) for k,v in result.items()}


def score_der(reference, hypothesis, regions, fixed_mapping=None):
    """Exact seconds, merged duplicate speaker tracks, optimal/fixed mapping."""
    ref = union_speaker_segments(clip_segments(reference, regions))
    hyp = union_speaker_segments(clip_segments(hypothesis, regions))
    events = defaultdict(lambda: [Counter(), Counter()])
    for kind, rows in enumerate((ref, hyp)):
        for a, b, label in rows:
            events[a][kind][label] += 1
            events[b][kind][label] -= 1
    active = [Counter(), Counter()]
    previous, atoms = None, []
    for time in sorted(events):
        if previous is not None and time > previous and (active[0] or active[1]):
            atoms.append((time-previous, set(active[0]), set(active[1])))
        for kind in range(2):
            active[kind].update(events[time][kind])
            active[kind] = Counter({k:v for k,v in active[kind].items() if v > 0})
        previous = time
    ref_labels = sorted({s for _, r, _ in atoms for s in r})
    hyp_labels = sorted({s for _, _, h in atoms for s in h})
    r_index, h_index = {s:i for i,s in enumerate(ref_labels)}, {s:i for i,s in enumerate(hyp_labels)}
    cooc = np.zeros((len(hyp_labels), len(ref_labels)))
    for seconds, r, h in atoms:
        for hs in h:
            for rs in r:
                cooc[h_index[hs], r_index[rs]] += seconds
    mapping = dict(fixed_mapping) if fixed_mapping is not None else {}
    if fixed_mapping is None and cooc.size:
        ii, jj = linear_sum_assignment(-cooc)
        mapping = {hyp_labels[i]:ref_labels[j] for i,j in zip(ii,jj) if cooc[i,j] > 0}
    total, missed, false_alarm, confusion = 0., 0., 0., 0.
    for seconds, r, h in atoms:
        correct = sum(mapping.get(label) in r for label in h)
        total += seconds * len(r)
        missed += seconds * max(0, len(r)-len(h))
        false_alarm += seconds * max(0, len(h)-len(r))
        confusion += seconds * (min(len(r), len(h))-correct)
    error = missed + false_alarm + confusion
    return dict(total_speaker_seconds=total, miss_seconds=missed,
                false_alarm_seconds=false_alarm, confusion_seconds=confusion,
                error_seconds=error, der=error/total if total else None, mapping=mapping)


def baseline_margin(row):
    scores, base = row['audio_scores'], row['baseline_speaker']
    return scores[base] - max((v for s,v in scores.items() if s != base), default=0.)


def fallback_pattern(row):
    return row['audio_scores'][row['baseline_speaker']] == 1. and all(
        v == 0. for s,v in row['audio_scores'].items() if s != row['baseline_speaker'])


@dataclass
class Recording:
    uri: str
    path: Path
    bank: dict
    rows: list
    embeddings: object = None
    valid: object = None
    embedding_model: str = ''
    embedding_path: str = ''
    protected: set = field(default_factory=set)
    overlap_edges: set = field(default_factory=set)
    profile_stats: dict = field(default_factory=dict)
    profile_pools: dict = field(default_factory=dict)
    datasets: dict = field(default_factory=dict)

    @property
    def baseline(self):
        return [r['baseline_speaker'] for r in self.rows]

    def segments(self, labels):
        return [(r['start'], r['end'], label) for r,label in zip(self.rows, labels)]


@dataclass
class Gold:
    reference: list
    regions: list
    timeline: Timeline
    baseline_mapping: dict
    row_stats: list
    baseline_score: dict


@dataclass
class Group:
    row: int
    candidates: list
    x: object
    allowed: list
    context_ready: bool = True


def load_embeddings(recording, root=None):
    metadata = recording.bank.get('speaker_embeddings_sidecar')
    choices = []
    if metadata and root is None:
        candidate = recording.path.parent / metadata
        if candidate.is_file():
            choices.append(candidate)
    if root:
        choices.extend(Path(root).rglob(recording.uri + '_speaker_embeddings.npz'))
    else:
        candidate = recording.path.parent / (recording.uri + '_speaker_embeddings.npz')
        if candidate.is_file():
            choices.append(candidate)
    choices = sorted(set(p.resolve() for p in choices))
    if not choices:
        return False
    if len(choices) > 1:
        raise ValueError(f'{recording.uri}: multiple embedding sidecars: {choices}')
    path = choices[0]
    expected_hash = recording.bank.get('speaker_embeddings_sha256')
    if expected_hash and sha256(path) != expected_hash:
        raise ValueError(f'{path}: embedding SHA256 differs from memory')
    with np.load(path, allow_pickle=False) as data:
        if not {'turn_ids', 'embeddings', 'valid'} <= set(data.files):
            raise ValueError(f'{path}: expected turn_ids, embeddings, valid')
        if 'version' in data and int(data['version']) != 1:
            raise ValueError(f'{path}: unsupported embedding schema')
        if 'uri' in data and str(data['uri']) != recording.uri:
            raise ValueError(f'{path}: URI does not match memory')
        ids = [str(x) for x in data['turn_ids']]
        vectors, valid = np.asarray(data['embeddings']), np.asarray(data['valid'])
        model = str(data['speaker_embedding_model']) if 'speaker_embedding_model' in data else ''
    expected = [r['id'] for r in recording.rows]
    if len(ids) != len(expected) or len(set(ids)) != len(ids) or set(ids) != set(expected):
        raise ValueError(f'{path}: embedding IDs do not match memory')
    if vectors.ndim != 2 or vectors.shape[0] != len(ids) or not vectors.shape[1]:
        raise ValueError(f'{path}: invalid embedding shape')
    if valid.shape != (len(ids),) or valid.dtype.kind != 'b':
        raise ValueError(f'{path}: invalid validity mask')
    if vectors.dtype.kind != 'f' or not np.all(np.isfinite(vectors)):
        raise ValueError(f'{path}: nonfinite/non-floating embeddings')
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(valid & ~np.isclose(norms, 1., atol=1e-3)) or np.any(~valid & (norms > 1e-6)):
        raise ValueError(f'{path}: valid embeddings must be unit vectors; invalid ones zero')
    known_model = recording.bank.get('speaker_embedding_model')
    if known_model and model and known_model != model:
        raise ValueError(f'{path}: embedding model differs from memory')
    index = {turn:i for i,turn in enumerate(ids)}
    order = [index[turn] for turn in expected]
    recording.embeddings = np.asarray(vectors[order], dtype=np.float64)
    recording.valid = valid[order]
    recording.embedding_model = model or known_model or ''
    recording.embedding_path = str(path)
    return True


def load_recordings(args):
    recordings = []
    for path in sorted(Path(args.memory_dir).rglob('*.memory.json')):
        bank = json.loads(path.read_text(encoding='utf-8'))
        if bank.get('version') != 1 or not bank.get('turns'):
            raise ValueError(f'{path}: unsupported/empty memory')
        uri = bank['uri']
        if not uri or any(c.isspace() for c in uri) or '/' in uri or '\\' in uri or uri in ('.','..'):
            raise ValueError(f'{path}: unsafe URI')
        rows = sorted(bank['turns'], key=lambda r:(r['start'], r['end'], r['id']))
        speakers = set(bank['speakers'])
        if any(not isinstance(s,str) or not s or any(c.isspace() for c in s) for s in speakers):
            raise ValueError(f'{path}: invalid speaker labels')
        if len({r['id'] for r in rows}) != len(rows):
            raise ValueError(f'{path}: duplicate turn IDs')
        for row in rows:
            a,b = float(row['start']),float(row['end'])
            if not math.isfinite(a+b) or a < 0 or a >= b:
                raise ValueError(f'{path}: invalid turn interval')
            if set(row['audio_scores']) != speakers or row['baseline_speaker'] not in speakers:
                raise ValueError(f'{path}: inconsistent speaker scores')
            if any(not math.isfinite(v) or not 0 <= v <= 1 for v in row['audio_scores'].values()):
                raise ValueError(f'{path}: invalid acoustic score')
            if row.get('independent_profile') is not None and not isinstance(row['independent_profile'],bool):
                raise ValueError(f'{path}: independent_profile must be true, false or null')
            row['duration'] = b-a
        recording = Recording(uri, path, bank, rows)
        if any(stage in args.stages for stage in CONTEXT_STAGES):
            validate_context(bank)
        for i,row in enumerate(rows):
            if row.get('overlap', False):
                recording.protected.add(i)
            for j in range(i+1, len(rows)):
                other = rows[j]
                if other['start'] >= row['end'] - 1e-7:
                    break
                recording.protected.update((i,j))
                if row['baseline_speaker'] != other['baseline_speaker']:
                    recording.overlap_edges.add(tuple(sorted((row['baseline_speaker'],other['baseline_speaker']))))
        for speaker in bank['speakers']:
            pool = [r for r in rows if r['baseline_speaker'] == speaker
                    and not fallback_pattern(r) and r.get('independent_profile') is not False]
            scores = [r['audio_scores'][speaker] for r in pool]
            recording.profile_stats[speaker] = (len(pool), sum(r['duration'] for r in pool),
                                                float(np.std(scores)) if scores else 0.)
        load_embeddings(recording, args.embeddings_dir)
        recordings.append(recording)
    if not recordings or len({r.uri for r in recordings}) != len(recordings):
        raise ValueError('No memories, or duplicate recording URIs')
    identities = {(r.embedding_model, r.embeddings.shape[1]) for r in recordings if r.embeddings is not None}
    if len(identities) > 1:
        raise ValueError(f'Use one speaker embedding model/dimension per experiment: {identities}')
    if any(stage in args.stages for stage in CONTEXT_STAGES):
        identities = {json.dumps(context_identity(r.bank),sort_keys=True) for r in recordings}
        if len(identities) != 1:
            raise ValueError('Hybrid memories must use the same text/ASR model and causal context recipe')
    return recordings


def make_gold(recording, args, uem):
    reference = read_rttm(find_reference(args.ref_dir, recording.uri), recording.uri)
    if args.uem and recording.uri not in uem:
        raise ValueError(f'{recording.uri}: missing UEM entry')
    regions = uem.get(recording.uri)
    if regions is None:
        all_segments = reference + recording.segments(recording.baseline)
        regions = [[min(s[0] for s in all_segments), max(s[1] for s in all_segments)]]
    excluded = []
    if args.collar:
        half = args.collar / 2
        excluded.extend((t-half,t+half) for a,b,_ in reference for t in (a,b))
    if args.ignore_overlap:
        excluded.extend((a,b) for a,b,speakers in Timeline(reference).atoms if len(speakers) > 1)
    regions = subtract_intervals(regions, excluded)
    timeline = Timeline(clip_segments(reference, regions))
    base = score_der(reference, recording.segments(recording.baseline), regions)
    if base['total_speaker_seconds'] <= 0:
        raise ValueError(f'{recording.uri}: no scored reference speech')
    return Gold(reference, regions, timeline, base['mapping'],
                [timeline.stats(r['start'],r['end']) for r in recording.rows], base)


def candidates_for(row, args):
    scores, base = row['audio_scores'], row['baseline_speaker']
    ranked = sorted(scores, key=lambda s:(-scores[s],s))
    candidates = [s for s in ranked[:args.top_k] if s != base
                  and scores[s] >= scores[base]-args.max_audio_drop]
    return [base] + candidates  # baseline wins exact ties


def eligibility(recording, index, args):
    row = recording.rows[index]
    if index in recording.protected:
        return 'overlap_protected'
    if not row.get('ambiguous',False):
        return 'not_ambiguous'
    if row['duration'] < args.min_target_seconds:
        return 'short_target'
    if fallback_pattern(row):
        return 'fallback_scores'
    if row.get('independent_profile') is False:
        return 'no_independent_profile'
    if args.strict_profiles and row.get('independent_profile') is not True:
        return 'unknown_independent_profile'
    if len(candidates_for(row,args)) < 2:
        return 'one_candidate'
    return 'eligible'


def score_features(recording, row, speaker):
    scores, base = row['audio_scores'], row['baseline_speaker']
    ranked = sorted(scores, key=lambda s:(-scores[s],s))
    ordered = sorted(scores.values(), reverse=True)
    score, baseline = scores[speaker], scores[base]
    others = [v for s,v in scores.items() if s != speaker]
    count, seconds, dispersion = recording.profile_stats[speaker]
    duration = math.log1p(row['duration'])
    return [score, baseline, score-baseline, score-ordered[0],
            score-max(others,default=0.), ordered[0]-(ordered[1] if len(ordered)>1 else 0.),
            baseline_margin(row), ranked.index(speaker)/max(len(ranked)-1,1),
            float(speaker==base), float(speaker==ranked[0]), duration,
            float(row['duration']<2), (score-baseline)*duration,
            math.log1p(len(scores)), float(np.mean(ordered)), float(np.std(ordered)),
            math.log1p(count), math.log1p(seconds), dispersion,
            float(row.get('independent_profile') is not None),
            float(row.get('independent_profile') is True)]


def initialize_profiles(recording, args):
    if recording.embeddings is None:
        return
    for speaker in recording.bank['speakers']:
        recording.profile_pools[speaker] = [i for i,r in enumerate(recording.rows)
            if r['baseline_speaker']==speaker and i not in recording.protected and recording.valid[i]
            and args.min_reference_seconds <= r['duration'] <= args.max_reference_seconds
            and not fallback_pattern(r) and r.get('independent_profile') is not False
            and (not args.strict_profiles or r.get('independent_profile') is True)
            and baseline_margin(r) >= args.reference_margin]


def verification_features(recording, target_index, speaker, args):
    target = recording.rows[target_index]
    pool = [i for i in recording.profile_pools.get(speaker,[]) if i != target_index
            and (recording.rows[i]['end'] <= target['start'] or recording.rows[i]['start'] >= target['end'])]
    if not pool:
        return [0.] * 8
    vectors = recording.embeddings[pool]
    # Similarity to a robust coordinate median selects a consistent core without
    # constructing a quadratic speaker-pool matrix. The target is excluded first.
    median = np.median(vectors, axis=0)
    norm = np.linalg.norm(median)
    consistency = vectors @ (median/norm) if norm > 1e-12 else np.zeros(len(pool))
    selected = sorted(range(len(pool)), key=lambda j:(-consistency[j],recording.rows[pool[j]]['id']))[:args.references]
    indices = [pool[j] for j in selected]
    refs = recording.embeddings[indices]
    weights = np.array([min(recording.rows[i]['duration'],5.) for i in indices])
    centroid = np.average(refs,axis=0,weights=weights)
    norm = np.linalg.norm(centroid)
    centroid = centroid/norm if norm > 1e-12 else np.zeros_like(centroid)
    similarities = refs @ recording.embeddings[target_index]
    return [float(centroid @ recording.embeddings[target_index]),
            float(similarities.mean()),float(similarities.min()),float(similarities.max()),
            float(similarities.std()),float(np.mean(refs @ centroid)),
            math.log1p(len(indices)),math.log1p(float(weights.sum()))]


def make_dataset(recording, stage, args):
    groups, reasons = [], {}
    for i,row in enumerate(recording.rows):
        reason = eligibility(recording,i,args)
        if stage=='embeddings' and reason=='eligible' and not recording.valid[i]:
            reason = 'invalid_target_embedding'
        reasons[i] = reason
        if reason != 'eligible':
            continue
        candidates = candidates_for(row,args)
        x = [score_features(recording,row,s) for s in candidates]
        allowed = [True] * len(candidates)
        context_ready = True
        if stage=='embeddings':
            features = [verification_features(recording,i,s,args) for s in candidates]
            base_similarity = features[0][0]
            base_count = round(math.expm1(features[0][6]))
            for j in range(len(candidates)):
                x[j] += features[j] + [features[j][0]-base_similarity,base_similarity]
                if j:
                    allowed[j] = base_count >= args.min_references and round(math.expm1(features[j][6])) >= args.min_references
        if stage in CONTEXT_STAGES:
            for j,speaker in enumerate(candidates):
                x[j] += extra_features(row,speaker,stage)
            context_ready,allowed = context_support(row,candidates,stage,args.min_context_references)
        groups.append(Group(i,candidates,np.asarray(x,dtype=np.float64),allowed,context_ready))
    recording.datasets[stage] = (groups,reasons)
    return groups,reasons


def training_arrays(recordings, gold, stage, args):
    x, y, weights = [], [], []
    used_turns = 0
    for recording in recordings:
        if stage not in recording.datasets:
            continue
        context = gold[recording.uri]
        for group in recording.datasets[stage][0]:
            if stage in CONTEXT_STAGES and not group.context_ready:
                continue
            stats = context.row_stats[group.row]
            if stats['single']/recording.rows[group.row]['duration'] < args.train_min_coverage or stats['purity'] < args.train_min_purity:
                continue
            used_turns += 1
            for speaker,features,allowed in zip(group.candidates,group.x,group.allowed):
                if stage in CONTEXT_STAGES and not allowed:
                    continue
                correct = stats['mono'].get(context.baseline_mapping.get(speaker),0.)
                # Two weighted labels implement a duration-weighted soft target.
                for label,seconds in ((1,correct),(0,stats['single']-correct)):
                    if seconds > 1e-8:
                        x.append(features); y.append(label); weights.append(seconds/len(group.candidates))
    width = len(feature_names(stage))
    return np.asarray(x,dtype=float).reshape(-1,width),np.asarray(y,dtype=int),np.asarray(weights),used_turns


def feature_names(stage):
    names = list(SCORE_FEATURES)
    if stage == 'embeddings':
        names += list(EMBED_FEATURES)
    if stage in ('scores_semantic','hybrid'):
        names += list(SEMANTIC_FEATURES)
    if stage in ('scores_temporal','hybrid'):
        names += list(TEMPORAL_FEATURES)
    return names


def fit_reranker(recordings, gold, stage, args):
    x,y,weights,turns = training_arrays(recordings,gold,stage,args)
    model = dict(schema=SCHEMA,stage=stage,feature_names=feature_names(stage),
                 training_uris=[r.uri for r in recordings],training_turns=turns,
                 training_rows=len(y),positive_seconds=float(weights[y==1].sum()),
                 negative_seconds=float(weights[y==0].sum()),available=False)
    if stage in CONTEXT_STAGES:
        model['context_identity'] = context_identity(recordings[0].bank)
    if not len(y) or len(set(y)) < 2:
        model['reason'] = 'insufficient_training_classes'
        return model
    mean = np.average(x,axis=0,weights=weights)
    scale = np.sqrt(np.average((x-mean)**2,axis=0,weights=weights))
    scale[scale < 1e-8] = 1.
    learner = LogisticRegression(C=args.regularization_c,max_iter=1000,solver='lbfgs',tol=1e-6)
    learner.fit((x-mean)/scale,y,sample_weight=weights)
    model.update(available=True,mean=mean.tolist(),scale=scale.tolist(),
                 coefficients=learner.coef_[0].tolist(),intercept=float(learner.intercept_[0]),
                 iterations=int(learner.n_iter_[0]))
    return model


def predict_groups(recording, stage, model):
    predictions = []
    if model.get('feature_names') != feature_names(stage):
        raise ValueError(f'{stage}: feature schema mismatch; retrain the model')
    if stage in CONTEXT_STAGES and model.get('context_identity') != context_identity(recording.bank):
        raise ValueError(f'{recording.uri}: text/ASR model or context recipe differs from training')
    if not model['available']:
        return predictions
    mean,scale,coef = (np.asarray(model[k]) for k in ('mean','scale','coefficients'))
    for group in recording.datasets[stage][0]:
        probabilities = expit(((group.x-mean)/scale) @ coef + model['intercept'])
        valid = [i for i,allowed in enumerate(group.allowed) if allowed]
        chosen = max(valid,key=lambda i:(probabilities[i],-i))
        predictions.append(dict(row=group.row,speaker=group.candidates[chosen],
            probability=float(probabilities[chosen]),baseline_probability=float(probabilities[0]),
            gain=float(probabilities[chosen]-probabilities[0]),
            candidates=group.candidates,probabilities=probabilities.tolist()))
    return predictions


def apply_policy(recording, predictions, policy):
    labels = recording.baseline.copy()
    for prediction in predictions:
        if prediction.get('fallback_to_scores',False):
            labels[prediction['row']] = prediction['fallback_speaker']
            continue
        if policy.get('keep_baseline',False):
            continue
        if prediction['probability'] >= policy['min_probability'] and prediction['gain'] >= policy['min_gain']:
            labels[prediction['row']] = prediction['speaker']
    return labels


def route_context(recording, stage, predictions, acoustic_predictions, acoustic_policy):
    """Keep the exact acoustic decision when contextual evidence is unavailable."""
    if stage not in CONTEXT_STAGES:
        return predictions
    labels = apply_policy(recording,acoustic_predictions,acoustic_policy)
    proposed = {p['row']:p for p in predictions}
    acoustic = {p['row']:p for p in acoustic_predictions}
    result = []
    for group in recording.datasets[stage][0]:
        fallback_label = labels[group.row]
        acoustic_unsupported = (fallback_label in group.candidates
                                and not group.allowed[group.candidates.index(fallback_label)])
        if group.context_ready and group.row in proposed and not acoustic_unsupported:
            result.append(proposed[group.row])
        else:
            prediction = dict(acoustic.get(group.row,dict(row=group.row,speaker=fallback_label,
                probability=0.,baseline_probability=0.,gain=0.,candidates=group.candidates,
                probabilities=[0.]*len(group.candidates))))
            prediction.update(fallback_to_scores=True,fallback_speaker=fallback_label,
                fallback_reason='insufficient_context' if not group.context_ready else
                                'acoustic_choice_without_context' if acoustic_unsupported else 'context_model_unavailable')
            result.append(prediction)
    return result


def fixed_gain(recording, context, labels):
    return sum(context.row_stats[i]['cooc'].get(context.baseline_mapping.get(label),0.)
               - context.row_stats[i]['cooc'].get(context.baseline_mapping.get(row['baseline_speaker']),0.)
               for i,(row,label) in enumerate(zip(recording.rows,labels)))


def select_policy(recordings, gold, predictions, args):
    baseline_policy = dict(keep_baseline=True)
    initial = [(r,apply_policy(r,predictions.get(r.uri,[]),baseline_policy)) for r in recordings]
    initial_gain = sum(fixed_gain(r,gold[r.uri],labels) for r,labels in initial)
    initial_changes = sum(sum(a!=b for a,b in zip(r.baseline,labels)) for r,labels in initial)
    best = dict(keep_baseline=True,validation_gain_seconds=initial_gain,validation_changes=initial_changes)
    best_key = (round(initial_gain,8),-initial_changes)
    for minimum in args.probability_grid:
        for gain in args.gain_grid:
            policy = dict(keep_baseline=False,min_probability=minimum,min_gain=gain)
            reduction,changes = 0.,0
            for recording in recordings:
                labels = apply_policy(recording,predictions.get(recording.uri,[]),policy)
                reduction += fixed_gain(recording,gold[recording.uri],labels)
                changes += sum(a!=b for a,b in zip(labels,recording.baseline))
            key = (round(reduction,8),-changes)
            if key > best_key:
                best_key = key
                best = dict(**policy,validation_gain_seconds=reduction,validation_changes=changes)
    return best


def inner_predictions(recordings, gold, stage, args):
    # The acoustic OOF reference is shared by all contextual ablations. Thresholds
    # use training OOF labels only; no outer held-out/dev labels enter this cache.
    cache = getattr(args,'_acoustic_oof_cache',{})
    key = tuple(sorted((r.uri,id(r)) for r in recordings))
    if stage == 'scores' and key in cache:
        return cache[key]
    predictions, logs = {}, []
    for held in recordings:
        train = [r for r in recordings if r.uri != held.uri]
        model = fit_reranker(train,gold,stage,args)
        predictions[held.uri] = predict_groups(held,stage,model) if stage in held.datasets else []
        logs.append(dict(validation_uri=held.uri,training_uris=model['training_uris'],available=model['available']))
    if stage == 'scores':
        cache[key] = (predictions,logs)
        args._acoustic_oof_cache = cache
    if stage in CONTEXT_STAGES:
        acoustic,_ = inner_predictions(recordings,gold,'scores',args)
        acoustic_policy = select_policy(recordings,gold,acoustic,args)
        predictions = {r.uri:route_context(r,stage,predictions[r.uri],acoustic.get(r.uri,[]),acoustic_policy)
                       for r in recordings}
    return predictions,logs


def route_training_fallback(recording, stage, predictions, training, gold, args):
    if stage not in CONTEXT_STAGES:
        return predictions
    acoustic_oof,_ = inner_predictions(training,gold,'scores',args)
    policy = select_policy(training,gold,acoustic_oof,args)
    model = fit_reranker(training,gold,'scores',args)
    return route_context(recording,stage,predictions,predict_groups(recording,'scores',model),policy)


def clustering_input(recording,args):
    return [i for i,row in enumerate(recording.rows)
            if recording.valid[i] and i not in recording.protected
            and args.min_cluster_seconds <= row['duration'] <= args.max_cluster_seconds]


def ahc_labels(recording,args,threshold):
    indices = clustering_input(recording,args)
    if len(indices) > args.max_cluster_turns:
        raise ValueError(f'{recording.uri}: {len(indices)} AHC samples exceed --max-cluster-turns; '
                         'increase the explicit limit if sufficient RAM is available')
    if len(indices) < 2:
        return indices,np.zeros(len(indices),dtype=int)
    distances = np.clip(pdist(recording.embeddings[indices],metric='cosine'),0.,2.)
    tree = linkage(distances,method='average')
    return indices,fcluster(tree,threshold,criterion='distance')-1


def transfer_cluster_labels(recording,indices,assignments,prefix):
    """Transfer labels to short/invalid/protected turns using unlabeled votes.

    Concurrent baseline speakers retain distinct names. A baseline label may
    split among valid turns, whereas turns without a usable vector inherit that
    baseline label's strongest compatible cluster. No gold participates.
    """
    clustered = {i:f'{prefix}_{int(label):04d}' for i,label in zip(indices,assignments)}
    votes = defaultdict(Counter)
    for i,label in clustered.items():
        votes[recording.rows[i]['baseline_speaker']][label] += min(recording.rows[i]['duration'],5.)
    neighbors = defaultdict(set)
    for a,b in recording.overlap_edges:
        neighbors[a].add(b); neighbors[b].add(a)
    fallback = {}
    speakers = sorted(recording.bank['speakers'],key=lambda s:(-sum(votes[s].values()),s))
    for speaker in speakers:
        excluded = {fallback[n] for n in neighbors[speaker] if n in fallback}
        options = sorted(votes[speaker],key=lambda label:(-votes[speaker][label],label))
        fallback[speaker] = next((label for label in options if label not in excluded),'BASE_'+speaker)
    return [clustered.get(i,fallback[row['baseline_speaker']]) for i,row in enumerate(recording.rows)]


def recluster(recording,args,threshold):
    indices,labels = ahc_labels(recording,args,threshold)
    return transfer_cluster_labels(recording,indices,labels,'AHC'),dict(
        clustered_turns=len(indices),clusters=len(set(labels.tolist())),cosine_distance_threshold=threshold)


def fit_plda(recordings,gold,args):
    """Regularized moment PLDA in the provided embedding space, training only.

    The whitening transform yields identity within-speaker covariance and a
    diagonal between-speaker covariance, as required by the official VBx API.
    This is a fold-trained experimental backend, not a bundled pretrained PLDA.
    """
    grouped = defaultdict(list)
    identities = set()
    for recording in recordings:
        if recording.embeddings is None:
            continue
        identities.add((recording.embedding_model,recording.embeddings.shape[1]))
        for i,row in enumerate(recording.rows):
            stats = gold[recording.uri].row_stats[i]
            if not recording.valid[i] or i in recording.protected or row['duration'] < args.min_cluster_seconds:
                continue
            if stats['single']/row['duration'] < args.train_min_coverage or stats['purity'] < args.train_min_purity:
                continue
            grouped[(recording.uri,stats['dominant'])].append(recording.embeddings[i])
    groups = [np.asarray(values) for values in grouped.values() if len(values)>=2]
    if len(groups) < 2:
        return None
    if len(identities)!=1:
        raise ValueError('PLDA requires one consistent embedding space')
    name,dimension = next(iter(identities))
    means = np.stack([values.mean(axis=0) for values in groups])
    mean = means.mean(axis=0)
    within = sum((values-values.mean(axis=0)).T @ (values-values.mean(axis=0)) for values in groups)
    within /= sum(len(values)-1 for values in groups)
    between = (means-mean).T @ (means-mean)/len(groups)
    average_variance = max(float(np.trace(within)/dimension),1e-6)
    within = (1-args.plda_shrinkage)*within + args.plda_shrinkage*average_variance*np.eye(dimension)
    within += 1e-6*np.eye(dimension)
    eigenvalues,eigenvectors = eigh(between,within,check_finite=True)
    order = np.argsort(eigenvalues)[::-1][:min(args.plda_dim,dimension,len(groups)-1)]
    return dict(mean=mean,transform=eigenvectors[:,order].T,
                psi=np.maximum(eigenvalues[order],1e-6),embedding_model=name,
                training_uris=[r.uri for r in recordings],training_speakers=len(groups),
                training_vectors=sum(len(values) for values in groups),
                backend='regularized_moment_plda')


def save_plda(path,model):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,mean=model['mean'],transform=model['transform'],psi=model['psi'],
        embedding_model=np.asarray(model['embedding_model']),
        training_uris=np.asarray(model['training_uris']),
        training_speakers=np.asarray(model['training_speakers']),
        training_vectors=np.asarray(model['training_vectors']),backend=np.asarray(model['backend']))


def load_plda(path):
    with np.load(path,allow_pickle=False) as data:
        required={'mean','transform','psi','embedding_model'}
        if not required<=set(data.files):
            raise ValueError(f'{path}: PLDA NPZ needs {sorted(required)}')
        model={key:np.asarray(data[key],dtype=float) for key in ('mean','transform','psi')}
        model.update(embedding_model=str(data['embedding_model']),
                     training_uris=[str(x) for x in data['training_uris']] if 'training_uris' in data else [],
                     backend=str(data['backend']) if 'backend' in data else 'external')
    mean,transform,psi=(model[k] for k in ('mean','transform','psi'))
    if mean.ndim!=1 or transform.ndim!=2 or transform.shape!=(len(psi),len(mean)) or psi.ndim!=1:
        raise ValueError(f'{path}: invalid PLDA dimensions')
    if any(not np.all(np.isfinite(model[k])) for k in ('mean','transform','psi')) or np.any(psi<=0):
        raise ValueError(f'{path}: invalid PLDA values')
    return model


def load_vbx_module(path):
    path=Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f'VBx backend is missing: {path}. Copy vendor/vbx from the complete ZIP '
            'beside this script, or pass --vbx-module /path/to/VBx.py.')
    spec=importlib.util.spec_from_file_location('official_vbx_backend',path)
    if spec is None or spec.loader is None:
        raise ValueError(f'Cannot import VBx backend {path}')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module,'VBx',None)):
        raise ValueError(f'{path}: expected official VBx(X,Phi,...) function')
    return module


def run_vbx(recording,args,threshold,plda,backend):
    if recording.embedding_model!=plda['embedding_model'] or recording.embeddings.shape[1]!=len(plda['mean']):
        raise ValueError(f'{recording.uri}: PLDA and speaker embeddings are incompatible')
    indices,initial=ahc_labels(recording,args,threshold)
    if len(indices)<2:
        return recording.baseline.copy(),dict(status='baseline_fallback',reason='fewer_than_two_vbx_observations')
    x=(recording.embeddings[indices]-plda['mean']) @ plda['transform'].T
    gamma=np.zeros((len(indices),int(initial.max())+1))
    gamma[np.arange(len(initial)),initial]=1.
    gamma=softmax(gamma*args.vbx_initial_smoothing,axis=1)
    q,priors,objective=backend.VBx(x,plda['psi'],gamma=gamma,pi=gamma.shape[1],
        loopProb=args.vbx_loop_probability,Fa=args.vbx_fa,Fb=args.vbx_fb,
        maxIters=args.vbx_iterations,epsilon=1e-6)
    if q.shape!=gamma.shape or not np.all(np.isfinite(q)):
        raise ValueError(f'{recording.uri}: invalid VBx responsibilities')
    labels=q.argmax(axis=1)
    return transfer_cluster_labels(recording,indices,labels,'VBX'),dict(
        observations=len(indices),initial_clusters=gamma.shape[1],final_clusters=len(set(labels.tolist())),
        iterations=len(objective),objective=[float(row[0]) for row in objective],
        fa=args.vbx_fa,fb=args.vbx_fb,loop_probability=args.vbx_loop_probability,
        time_unit='one valid turn embedding; not a fixed-duration audio frame')


def choose_cluster_threshold(training,gold,args,cache):
    baseline_error=sum(gold[r.uri].baseline_score['error_seconds'] for r in training)
    best=dict(enabled=False,threshold=args.cluster_threshold_grid[0],training_error_seconds=baseline_error)
    for threshold in args.cluster_threshold_grid:
        error=sum(cache[(r.uri,threshold)][2]['error_seconds'] for r in training if r.embeddings is not None)
        error+=sum(gold[r.uri].baseline_score['error_seconds'] for r in training if r.embeddings is None)
        if error<best['training_error_seconds']-1e-8:
            best=dict(enabled=True,threshold=threshold,training_error_seconds=error)
    return best


def write_rttm(path,recording,labels):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    segments=union_speaker_segments(recording.segments(labels))
    path.write_text(''.join(f'SPEAKER {recording.uri} 1 {a:.6f} {b-a:.6f} <NA> <NA> {s} <NA> <NA>\n'
                            for a,b,s in segments),encoding='utf-8')


def metric_row(recording,stage,score,status='ok',reason='',labels=None):
    return dict(uri=recording.uri,stage=stage,status=status,reason=reason,
        der_percent=100*score['der'] if score and score['der'] is not None else None,
        total_speaker_seconds=score['total_speaker_seconds'] if score else None,
        miss_seconds=score['miss_seconds'] if score else None,
        false_alarm_seconds=score['false_alarm_seconds'] if score else None,
        confusion_seconds=score['confusion_seconds'] if score else None,
        error_seconds=score['error_seconds'] if score else None,
        output_speakers=len(set(labels)) if labels is not None else None)


def summarize_metrics(rows):
    summaries={}
    baseline={row['uri']:row for row in rows if row['stage']=='baseline' and row['der_percent'] is not None}
    for stage in AVAILABLE_STAGES:
        if stage in CONTEXT_STAGES and not any(row['stage']==stage for row in rows):
            continue
        valid=[row for row in rows if row['stage']==stage and row['der_percent'] is not None]
        total=sum(row['total_speaker_seconds'] for row in valid)
        error=sum(row['error_seconds'] for row in valid)
        base_error=sum(baseline[row['uri']]['error_seconds'] for row in valid)
        summaries[stage]=dict(recordings=len(valid),uris=[row['uri'] for row in valid],
            micro_der_percent=100*error/total if total else None,
            macro_der_percent=float(np.mean([row['der_percent'] for row in valid])) if valid else None,
            paired_baseline_der_percent=100*base_error/total if total else None,
            error_reduction_seconds=base_error-error if total else None,
            miss_seconds=sum(row['miss_seconds'] for row in valid),
            false_alarm_seconds=sum(row['false_alarm_seconds'] for row in valid),
            confusion_seconds=sum(row['confusion_seconds'] for row in valid))
    return summaries


def inference_parameters(args):
    names=('top_k','max_audio_drop','min_target_seconds','strict_profiles',
           'min_reference_seconds','max_reference_seconds','reference_margin','references','min_references',
           'min_cluster_seconds','max_cluster_seconds','max_cluster_turns',
           'vbx_initial_smoothing','vbx_loop_probability','vbx_fa','vbx_fb','vbx_iterations',
           'min_context_references')
    return {key:getattr(args,key) for key in names}


def decision_rows(recording,stage,labels,predictions,policy,model):
    by_row={p['row']:p for p in predictions}
    reasons=recording.datasets[stage][1]
    result=[]
    for i,(row,label) in enumerate(zip(recording.rows,labels)):
        p=by_row.get(i)
        reason=reasons[i]
        if reason=='eligible':
            reason='acoustic_fallback' if p and p.get('fallback_to_scores') else 'model_unavailable' if not model['available'] else 'kept_baseline' if label==row['baseline_speaker'] else 'changed'
        result.append(dict(uri=recording.uri,id=row['id'],start=row['start'],end=row['end'],
            baseline_speaker=row['baseline_speaker'],speaker=label,changed=label!=row['baseline_speaker'],
            status=reason,proposed=p['speaker'] if p else None,
            probability=p['probability'] if p else None,baseline_probability=p['baseline_probability'] if p else None,
            probability_gain=p['gain'] if p else None,
            candidates='|'.join(p['candidates']) if p else '',
            candidate_probabilities=json.dumps(p['probabilities']) if p else '',
            policy_keep_baseline=policy.get('keep_baseline',False),
            fallback_to_scores=p.get('fallback_to_scores',False) if p else False,
            fallback_reason=p.get('fallback_reason','') if p else '',
            query_words=row.get('hybrid_context',{}).get('word_count'),
            semantic_scores=json.dumps({s:v[0] for s,v in row.get('hybrid_context',{}).get('candidates',{}).items()}) if stage in CONTEXT_STAGES else ''))
    return result


def evaluate(args):
    if args.models_dir:
        return evaluate_frozen(args)
    recordings=load_recordings(args)
    if len(recordings)<3:
        raise ValueError('Nested leave-one-recording-out requires at least three recordings')
    if args.require_all_stages and any(stage in args.stages for stage in ('embeddings','recluster','vbx')) and any(r.embeddings is None for r in recordings):
        raise ValueError('--require-all-stages: missing embedding sidecar(s)')
    output=prepare_output(args.output_dir)
    uem=read_uem(args.uem)
    gold={r.uri:make_gold(r,args,uem) for r in recordings}
    stages=args.stages
    backend=load_vbx_module(args.vbx_module) if 'vbx' in stages and any(r.embeddings is not None for r in recordings) else None
    external_plda=load_plda(args.plda_npz) if args.plda_npz else None
    if external_plda and set(external_plda['training_uris']) & {r.uri for r in recordings}:
        raise ValueError('External PLDA declares training on evaluation recordings; use fold-trained PLDA')
    provenance=[]
    for recording in recordings:
        unknown=sum(r.get('independent_profile') is None for r in recording.rows)
        print(f'{recording.uri}: {len(recording.rows)} turns; unknown profiles={unknown}; '
              f'embeddings={recording.embedding_path or "MISSING"}',flush=True)
        initialize_profiles(recording,args)
        for stage in ('scores',) + CONTEXT_STAGES:
            if stage in stages:
                make_dataset(recording,stage,args)
        if 'embeddings' in stages and recording.embeddings is not None:
            make_dataset(recording,'embeddings',args)
        provenance.append(dict(uri=recording.uri,memory=str(recording.path),memory_sha256=sha256(recording.path),
            embeddings=recording.embedding_path or None,
            embeddings_sha256=sha256(recording.embedding_path) if recording.embedding_path else None,
            embedding_model=recording.embedding_model,unknown_profiles=unknown))
    metrics,folds,oof= [],[],{stage:{} for stage in SUPERVISED_STAGES}
    for recording in recordings:
        write_rttm(output/'rttm'/'baseline'/(recording.uri+'.rttm'),recording,recording.baseline)
        metrics.append(metric_row(recording,'baseline',gold[recording.uri].baseline_score,labels=recording.baseline))
    cluster_cache={}
    if any(stage in stages for stage in ('recluster','vbx')):
        for recording in recordings:
            if recording.embeddings is None:
                continue
            for threshold in args.cluster_threshold_grid:
                labels,diagnostics=recluster(recording,args,threshold)
                score=score_der(gold[recording.uri].reference,recording.segments(labels),gold[recording.uri].regions)
                cluster_cache[(recording.uri,threshold)]=(labels,diagnostics,score)
    for held in recordings:
        training=[r for r in recordings if r.uri!=held.uri]
        fold=dict(held_out=held.uri,training_uris=[r.uri for r in training],stages={})
        print(f'Outer fold: test={held.uri}; train={",".join(r.uri for r in training)}',flush=True)
        for stage in SUPERVISED_STAGES:
            if stage not in stages:
                continue
            if stage not in held.datasets:
                metrics.append(metric_row(held,stage,None,status='skipped',reason='missing_embedding_sidecar'))
                continue
            inner,inner_logs=inner_predictions(training,gold,stage,args)
            policy=select_policy(training,gold,inner,args)
            model=fit_reranker(training,gold,stage,args)
            predictions=predict_groups(held,stage,model)
            predictions=route_training_fallback(held,stage,predictions,training,gold,args)
            oof[stage][held.uri]=predictions
            labels=apply_policy(held,predictions,policy)
            score=score_der(gold[held.uri].reference,held.segments(labels),gold[held.uri].regions)
            fixed=score_der(gold[held.uri].reference,held.segments(labels),gold[held.uri].regions,gold[held.uri].baseline_mapping)
            status='ok' if model['available'] else 'acoustic_fallback' if stage in CONTEXT_STAGES else 'baseline_fallback'
            metrics.append(metric_row(held,stage,score,status=status,labels=labels))
            write_rttm(output/'rttm'/stage/(held.uri+'.rttm'),held,labels)
            save_csv(output/'decisions'/stage/(held.uri+'.csv'),decision_rows(held,stage,labels,predictions,policy,model))
            save_json(output/'fold_models'/held.uri/(stage+'.json'),dict(model=model,policy=policy))
            fold['stages'][stage]=dict(policy=policy,inner_folds=inner_logs,
                training_turns=model['training_turns'],model_available=model['available'],
                changed=sum(a!=b for a,b in zip(labels,held.baseline)),
                fixed_mapping_error_reduction_seconds=gold[held.uri].baseline_score['error_seconds']-fixed['error_seconds'])
            print(f'  {stage}: DER={100*score["der"]:.3f}%; changes={fold["stages"][stage]["changed"]}; policy={policy}',flush=True)
        if any(stage in stages for stage in ('recluster','vbx')):
            if held.embeddings is None:
                for stage in ('recluster','vbx'):
                    if stage in stages:
                        metrics.append(metric_row(held,stage,None,status='skipped',reason='missing_embedding_sidecar'))
            else:
                policy=choose_cluster_threshold(training,gold,args,cluster_cache)
                threshold=policy['threshold']
                if 'recluster' in stages:
                    labels,diagnostics,_=cluster_cache[(held.uri,threshold)]
                    if not policy['enabled']:
                        labels=held.baseline.copy()
                    score=score_der(gold[held.uri].reference,held.segments(labels),gold[held.uri].regions)
                    status='ok' if policy['enabled'] else 'baseline_fallback'
                    metrics.append(metric_row(held,'recluster',score,status=status,reason='' if policy['enabled'] else 'no_training_gain',labels=labels))
                    write_rttm(output/'rttm'/'recluster'/(held.uri+'.rttm'),held,labels)
                    fold['stages']['recluster']=dict(policy=policy,diagnostics=diagnostics)
                if 'vbx' in stages:
                    plda=external_plda or fit_plda(training,gold,args)
                    if plda is None:
                        metrics.append(metric_row(held,'vbx',None,status='skipped',reason='insufficient_training_embeddings_for_plda'))
                        if args.require_all_stages:
                            raise ValueError(f'{held.uri}: cannot train fold PLDA')
                    else:
                        save_plda(output/'fold_models'/held.uri/'plda.npz',plda)
                        labels,diagnostics=run_vbx(held,args,threshold,plda,backend)
                        score=score_der(gold[held.uri].reference,held.segments(labels),gold[held.uri].regions)
                        metrics.append(metric_row(held,'vbx',score,status=diagnostics.get('status','ok'),labels=labels))
                        write_rttm(output/'rttm'/'vbx'/(held.uri+'.rttm'),held,labels)
                        fold['stages']['vbx']=dict(initial_threshold=threshold,diagnostics=diagnostics,
                            plda_training_uris=plda['training_uris'],plda_backend=plda['backend'])
        folds.append(fold)
        save_json(output/'folds.json',folds)
        save_csv(output/'metrics.csv',metrics)
    # Final models are for future recordings. Their training fit is not reported
    # as test performance; their policies use outer out-of-fold predictions.
    final_dir=output/'models'
    for stage in SUPERVISED_STAGES:
        if stage not in stages or not any(stage in r.datasets for r in recordings):
            continue
        model=fit_reranker(recordings,gold,stage,args)
        policy=select_policy(recordings,gold,oof[stage],args)
        identities={(r.embedding_model,r.embeddings.shape[1]) for r in recordings if r.embeddings is not None}
        save_reranker_bundle(final_dir/(stage+'.json'),model,policy,args,
            embedding_identity=list(next(iter(identities))) if stage=='embeddings' and identities else None)
        if model['available']:
            save_csv(final_dir/(stage+'_coefficients.csv'),[dict(feature=name,coefficient=value)
                for name,value in zip(model['feature_names'],model['coefficients'])])
    if any(stage in stages for stage in ('recluster','vbx')) and cluster_cache:
        policy=choose_cluster_threshold(recordings,gold,args,cluster_cache)
        save_json(final_dir/'clustering.json',dict(policy=policy,parameters=inference_parameters(args)))
        if 'vbx' in stages:
            plda=external_plda or fit_plda(recordings,gold,args)
            if plda:
                save_plda(final_dir/'plda.npz',plda)
    summary=dict(schema=SCHEMA,settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if not k.startswith('_')},
        provenance=provenance,metrics=summarize_metrics(metrics),
        protocol=dict(outer='leave one recording out',inner='leave one training recording out for supervised policy',
            uem=str(args.uem) if args.uem else 'inferred reference/hypothesis extent; not corpus official UEM',
            collar_total_width_seconds=args.collar,ignore_overlap=args.ignore_overlap,
            tuning_objective='supervised: fixed-baseline-mapping error seconds; AHC: training DER seconds',
            vbx='official pinned algorithm + fold-trained moment PLDA; fixed Fa/Fb/loopP; per-turn observations'),
        versions=dependency_versions(),script_sha256=sha256(__file__),
        vbx_source_sha256=sha256(args.vbx_module) if backend is not None else None)
    save_json(output/'summary.json',summary)
    print_summary(summary['metrics'])
    return summary


def train(args):
    """Calibrate within the supplied training split and fit final models there."""
    recordings=load_recordings(args)
    if len(recordings)<2:
        raise ValueError('Training policy calibration requires at least two train recordings')
    needs_embeddings=any(s in args.stages for s in ('embeddings','recluster','vbx'))
    if args.require_all_stages and needs_embeddings and any(r.embeddings is None for r in recordings):
        raise ValueError('--require-all-stages: missing train embedding sidecar(s)')
    uem=read_uem(args.uem)
    gold={r.uri:make_gold(r,args,uem) for r in recordings}
    if 'vbx' in args.stages and any(r.embeddings is not None for r in recordings):
        load_vbx_module(args.vbx_module)  # preflight before fitting or writing models
    output=prepare_output(args.output_dir)
    models=output/'models'
    models.mkdir(parents=True,exist_ok=True)
    provenance=[]
    stages={}
    identities={(r.embedding_model,r.embeddings.shape[1]) for r in recordings if r.embeddings is not None}
    for recording in recordings:
        initialize_profiles(recording,args)
        for stage in SUPERVISED_STAGES:
            if stage in args.stages and (stage!='embeddings' or recording.embeddings is not None):
                make_dataset(recording,stage,args)
        reference=find_reference(args.ref_dir,recording.uri)
        provenance.append(dict(uri=recording.uri,memory=str(recording.path),memory_sha256=sha256(recording.path),
            reference=str(reference),reference_sha256=sha256(reference),
            embeddings=recording.embedding_path or None,
            embeddings_sha256=sha256(recording.embedding_path) if recording.embedding_path else None,
            embedding_model=recording.embedding_model,
            unknown_profiles=sum(r.get('independent_profile') is None for r in recording.rows)))
    for stage in SUPERVISED_STAGES:
        if stage not in args.stages:
            continue
        if not any(stage in r.datasets for r in recordings):
            stages[stage]=dict(status='skipped',reason='missing_train_embeddings')
            continue
        print(f'Train {stage}: calibrating policies on {len(recordings)} train recordings only',flush=True)
        predictions,calibration=inner_predictions(recordings,gold,stage,args)
        policy=select_policy(recordings,gold,predictions,args)
        model=fit_reranker(recordings,gold,stage,args)
        save_reranker_bundle(models/(stage+'.json'),model,policy,args,
            embedding_identity=list(next(iter(identities))) if stage=='embeddings' and identities else None)
        save_json(output/'calibration'/(stage+'.json'),dict(folds=calibration,policy=policy,
            interpretation='train-only out-of-fold predictions used to select policy; not dev/test performance'))
        if model['available']:
            save_csv(models/(stage+'_coefficients.csv'),[dict(feature=n,coefficient=c)
                for n,c in zip(model['feature_names'],model['coefficients'])])
        stages[stage]=dict(status='trained' if model['available'] else 'acoustic_fallback' if stage in CONTEXT_STAGES else 'baseline_fallback',
            training_uris=model['training_uris'],training_turns=model['training_turns'],
            training_rows=model['training_rows'],policy=policy)
        print(f'  {stage}: {stages[stage]["status"]}; training turns={model["training_turns"]}; policy={policy}',flush=True)
    if any(s in args.stages for s in ('recluster','vbx')):
        embedded=[r for r in recordings if r.embeddings is not None]
        if not embedded:
            for stage in ('recluster','vbx'):
                if stage in args.stages:
                    stages[stage]=dict(status='skipped',reason='missing_train_embeddings')
        else:
            cache={}
            for recording in embedded:
                for threshold in args.cluster_threshold_grid:
                    labels,diagnostics=recluster(recording,args,threshold)
                    score=score_der(gold[recording.uri].reference,recording.segments(labels),gold[recording.uri].regions)
                    cache[(recording.uri,threshold)]=(labels,diagnostics,score)
            policy=choose_cluster_threshold(recordings,gold,args,cache)
            save_json(models/'clustering.json',dict(policy=policy,parameters=inference_parameters(args),
                training_uris=[r.uri for r in recordings]))
            if 'recluster' in args.stages:
                stages['recluster']=dict(status='trained',policy=policy,training_uris=[r.uri for r in recordings])
            if 'vbx' in args.stages:
                plda=load_plda(args.plda_npz) if args.plda_npz else fit_plda(recordings,gold,args)
                if plda is None:
                    stages['vbx']=dict(status='skipped',reason='insufficient_train_embeddings_for_plda')
                    if args.require_all_stages:
                        raise ValueError('Cannot fit train PLDA: insufficient clean repeated-speaker embeddings')
                else:
                    save_plda(models/'plda.npz',plda)
                    stages['vbx']=dict(status='trained',plda_backend=plda['backend'],
                        plda_training_uris=plda['training_uris'],initial_threshold=policy['threshold'])
    manifest=dict(schema=SCHEMA,command='train',training_uris=[r.uri for r in recordings],
        ref_dir=str(args.ref_dir),uem=str(args.uem) if args.uem else None,
        uem_sha256=sha256(args.uem) if args.uem else None,provenance=provenance,
        stages=stages,parameters=inference_parameters(args),script_sha256=sha256(__file__),
        versions=dependency_versions(),protocol=dict(
            policy_calibration='leave one training recording out; no dev/test gold',
            final_fit='all supplied training recordings',
            collar_total_width_seconds=args.collar,ignore_overlap=args.ignore_overlap))
    save_json(models/'training_manifest.json',manifest)
    save_json(output/'training_summary.json',manifest)
    print(f'Saved models trained on train only: {models}',flush=True)
    return manifest


def model_training_uris(directory,stages):
    """Collect declared training membership from new and legacy bundles."""
    directory=Path(directory)
    uris=set()
    manifest=directory/'training_manifest.json'
    if manifest.exists():
        uris.update(json.loads(manifest.read_text(encoding='utf-8')).get('training_uris',[]))
    for stage in stages:
        path=directory/(stage+'.json' if stage in SUPERVISED_STAGES else 'clustering.json')
        if stage=='baseline' or not path.is_file():
            continue
        bundle=json.loads(path.read_text(encoding='utf-8'))
        uris.update(bundle.get('training_uris',[]))
        uris.update(bundle.get('model',{}).get('training_uris',[]))
    if 'vbx' in stages and (directory/'plda.npz').is_file():
        uris.update(load_plda(directory/'plda.npz')['training_uris'])
    return uris


def evaluate_frozen(args):
    """Gold scores outputs only; all fitting/policy selection are disabled."""
    recordings=load_recordings(args)
    training=model_training_uris(args.models_dir,args.stages)
    reused=training & {r.uri for r in recordings}
    if reused:
        raise ValueError(f'Frozen evaluation contains training recordings: {sorted(reused)}; '
                         'use distinct train/dev/test memory folders')
    uem=read_uem(args.uem)
    gold={r.uri:make_gold(r,args,uem) for r in recordings}
    print(f'Evaluate frozen models from {args.models_dir}; fitting on evaluation data is disabled',flush=True)
    predict(args)  # this path consumes memories and saved model parameters, never gold
    output=Path(args.output_dir).resolve()
    predictions=json.loads((output/'prediction_manifest.json').read_text(encoding='utf-8'))
    metrics=[]
    for recording in recordings:
        for stage in args.stages:
            path=output/'rttm'/stage/(recording.uri+'.rttm')
            if not path.exists():
                diagnostic=next((p for p in predictions if p.get('stage')==stage
                                 and p.get('uri',recording.uri)==recording.uri),{})
                metrics.append(metric_row(recording,stage,None,status='skipped',
                    reason=diagnostic.get('reason','missing_prediction')))
                continue
            hypothesis=read_rttm(path,recording.uri)
            score=score_der(gold[recording.uri].reference,hypothesis,gold[recording.uri].regions)
            metrics.append(metric_row(recording,stage,score,labels=[s for _,_,s in hypothesis]))
    summary=dict(schema=SCHEMA,settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if not k.startswith('_')},
        training_uris=sorted(training),evaluation_uris=[r.uri for r in recordings],
        metrics=summarize_metrics(metrics),versions=dependency_versions(),script_sha256=sha256(__file__),
        protocol=dict(mode='frozen models; evaluation gold used only for scoring',
            fitting_on_evaluation_data=False,policy_tuning_on_evaluation_data=False,
            uem=str(args.uem) if args.uem else 'inferred reference/hypothesis extent',
            collar_total_width_seconds=args.collar,ignore_overlap=args.ignore_overlap))
    save_csv(output/'metrics.csv',metrics)
    save_json(output/'summary.json',summary)
    print_summary(summary['metrics'])
    return summary


def prepare_output(path):
    path=Path(path).resolve()
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f'{path}: choose a new/empty output directory; existing runs are preserved')
    path.mkdir(parents=True,exist_ok=True)
    return path


def dependency_versions():
    import importlib.metadata
    return {key:importlib.metadata.version(key) for key in ('numpy','scipy','scikit-learn','threadpoolctl')}


def print_summary(metrics):
    print('\nstage        files    DER %     paired baseline %    error reduction seconds',flush=True)
    for stage,summary in metrics.items():
        if summary['micro_der_percent'] is None:
            print(f'{stage:12} {summary["recordings"]:4}     SKIPPED',flush=True)
        else:
            print(f'{stage:12} {summary["recordings"]:4} {summary["micro_der_percent"]:10.3f} '
                  f'{summary["paired_baseline_der_percent"]:20.3f} {summary["error_reduction_seconds"]:24.3f}',flush=True)


def predict(args):
    recordings=load_recordings(args)
    output=prepare_output(args.output_dir)
    models=Path(args.models_dir)
    manifest=[]
    backend=None
    for stage in args.stages:
        if stage=='baseline':
            for recording in recordings:
                write_rttm(output/'rttm'/stage/(recording.uri+'.rttm'),recording,recording.baseline)
            continue
        path=models/(stage+'.json' if stage in SUPERVISED_STAGES else 'clustering.json')
        if not path.is_file():
            if args.require_all_stages:
                raise FileNotFoundError(path)
            manifest.append(dict(stage=stage,status='skipped',reason='missing_trained_model'))
            continue
        bundle=json.loads(path.read_text(encoding='utf-8'))
        if stage in SUPERVISED_STAGES and bundle['model'].get('schema')!=SCHEMA:
            raise ValueError(f'{path}: unsupported model schema')
        for key,value in bundle['parameters'].items():
            setattr(args,key,value)
        for recording in recordings:
            if stage in ('embeddings','recluster','vbx') and recording.embeddings is None:
                if args.require_all_stages:
                    raise ValueError(f'{recording.uri}: missing embeddings')
                manifest.append(dict(uri=recording.uri,stage=stage,status='skipped',reason='missing_embedding_sidecar'))
                continue
            if stage in SUPERVISED_STAGES:
                if stage=='embeddings' and bundle['embedding_identity'] != [recording.embedding_model,recording.embeddings.shape[1]]:
                    raise ValueError(f'{recording.uri}: incompatible embedding model/dimension')
                initialize_profiles(recording,args)
                make_dataset(recording,stage,args)
                predictions=predict_groups(recording,stage,bundle['model'])
                if stage in CONTEXT_STAGES:
                    acoustic_path=models/'scores.json'
                    if not acoustic_path.is_file():
                        raise FileNotFoundError(f'{acoustic_path}: contextual models require the acoustic fallback bundle')
                    if bundle.get('acoustic_fallback_sha256') != sha256(acoustic_path):
                        raise ValueError('Acoustic fallback model changed or belongs to another hybrid experiment')
                    acoustic=json.loads(acoustic_path.read_text(encoding='utf-8'))
                    if acoustic['parameters'] != bundle['parameters']:
                        raise ValueError('Acoustic fallback and contextual model use different inference parameters')
                    make_dataset(recording,'scores',args)
                    predictions=route_context(recording,stage,predictions,
                        predict_groups(recording,'scores',acoustic['model']),acoustic['policy'])
                labels=apply_policy(recording,predictions,bundle['policy'])
                save_csv(output/'decisions'/stage/(recording.uri+'.csv'),decision_rows(recording,stage,labels,predictions,bundle['policy'],bundle['model']))
            elif stage=='recluster':
                labels,_=recluster(recording,args,bundle['policy']['threshold']) if bundle['policy']['enabled'] else (recording.baseline.copy(),{})
            else:
                plda_path=models/'plda.npz'
                if not plda_path.exists():
                    if args.require_all_stages:
                        raise FileNotFoundError(plda_path)
                    manifest.append(dict(uri=recording.uri,stage=stage,status='skipped',reason='missing_plda'))
                    continue
                if backend is None:
                    backend=load_vbx_module(args.vbx_module)
                labels,_=run_vbx(recording,args,bundle['policy']['threshold'],load_plda(plda_path),backend)
            write_rttm(output/'rttm'/stage/(recording.uri+'.rttm'),recording,labels)
            manifest.append(dict(uri=recording.uri,stage=stage,status='ok',models=str(models),
                                 output_speakers=len(set(labels))))
    save_json(output/'prediction_manifest.json',manifest)
    print(f'Saved predictions to {output}',flush=True)


def float_grid(text):
    values=[float(x) for x in text.split(',')]
    if not values or any(not math.isfinite(v) for v in values):
        raise argparse.ArgumentTypeError('Expected finite comma-separated numbers')
    return values


def stage_list(text):
    stages=text.split(',')
    if len(set(stages))!=len(stages) or any(stage not in AVAILABLE_STAGES for stage in stages):
        raise argparse.ArgumentTypeError('Stages: '+','.join(AVAILABLE_STAGES))
    prefix=['baseline','scores'] if any(s in CONTEXT_STAGES for s in stages) else ['baseline']
    return list(dict.fromkeys(prefix+stages))


def parser():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command',choices=('train','evaluate','predict'))
    p.add_argument('--memory-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--ref-dir',type=Path)
    p.add_argument('--uem',type=Path)
    p.add_argument('--embeddings-dir',type=Path)
    p.add_argument('--models-dir',type=Path,help='Saved models: evaluate freezes them; predict uses them without gold')
    p.add_argument('--stages',type=stage_list,default=list(STAGES))
    p.add_argument('--require-all-stages',action='store_true')
    p.add_argument('--collar',type=float,default=0.,help='Total collar width; 0.25 removes +/-0.125 s around reference boundaries')
    p.add_argument('--ignore-overlap',action='store_true')
    p.add_argument('--top-k',type=int,default=3)
    p.add_argument('--max-audio-drop',type=float,default=.03)
    p.add_argument('--min-target-seconds',type=float,default=1.)
    p.add_argument('--strict-profiles',action='store_true',help='Require explicit independent_profile=True; old null profiles otherwise carry unknown metadata')
    p.add_argument('--min-reference-seconds',type=float,default=2.)
    p.add_argument('--max-reference-seconds',type=float,default=20.)
    p.add_argument('--reference-margin',type=float,default=.12)
    p.add_argument('--references',type=int,default=5)
    p.add_argument('--min-references',type=int,default=2)
    p.add_argument('--min-context-references',type=int,default=2,
                   help='Minimum independent past text anchors per candidate for contextual changes')
    p.add_argument('--train-min-coverage',type=float,default=.8)
    p.add_argument('--train-min-purity',type=float,default=.9)
    p.add_argument('--regularization-c',type=float,default=1.)
    p.add_argument('--probability-grid',type=float_grid,default=[.5,.65,.8,.9])
    p.add_argument('--gain-grid',type=float_grid,default=[.02,.05,.1,.2,.3])
    p.add_argument('--cluster-threshold-grid',type=float_grid,default=[.25,.35,.45,.55,.65],help='AHC cosine DISTANCE thresholds')
    p.add_argument('--min-cluster-seconds',type=float,default=1.)
    p.add_argument('--max-cluster-seconds',type=float,default=20.)
    p.add_argument('--max-cluster-turns',type=int,default=4000,help='Explicit guard on quadratic AHC work')
    p.add_argument('--plda-dim',type=int,default=64)
    p.add_argument('--plda-shrinkage',type=float,default=.1)
    p.add_argument('--plda-npz',type=Path,help='Optional externally trained compatible PLDA; otherwise fit training folds')
    p.add_argument('--vbx-module',type=Path,default=Path(__file__).resolve().parent/'vendor'/'vbx'/'VBx.py')
    p.add_argument('--vbx-fa',type=float,default=1.)
    p.add_argument('--vbx-fb',type=float,default=1.)
    p.add_argument('--vbx-loop-probability',type=float,default=.9)
    p.add_argument('--vbx-initial-smoothing',type=float,default=5.)
    p.add_argument('--vbx-iterations',type=int,default=30)
    p.add_argument('--threads',type=int,default=1)
    return p


def main(argv=None):
    p=parser(); args=p.parse_args(argv)
    if args.command in ('train','evaluate') and not args.ref_dir:
        p.error(f'{args.command} requires --ref-dir')
    if args.command=='train' and args.models_dir:
        p.error('train writes new models under output-dir/models; do not pass --models-dir')
    if args.command=='evaluate' and args.models_dir and args.plda_npz:
        p.error('Frozen evaluation loads the saved PLDA from --models-dir; do not pass --plda-npz')
    if args.command=='predict' and not args.models_dir:
        p.error('predict requires --models-dir')
    if args.command=='predict' and (args.ref_dir or args.uem or args.plda_npz):
        p.error('predict does not use gold/UEM/PLDA training inputs; it loads the saved model bundle')
    for key in ('top_k','references','min_references','min_context_references','max_cluster_turns','plda_dim','vbx_iterations','threads'):
        if getattr(args,key)<=0:
            p.error(f'{key} must be positive')
    for key in ('min_target_seconds','min_reference_seconds','max_reference_seconds','min_cluster_seconds',
                'max_cluster_seconds','regularization_c','vbx_fa','vbx_fb','vbx_initial_smoothing'):
        if not math.isfinite(getattr(args,key)) or getattr(args,key)<=0:
            p.error(f'{key} must be finite and positive')
    if args.collar<0 or not math.isfinite(args.collar):
        p.error('collar must be finite and nonnegative')
    for key in ('max_audio_drop','reference_margin','train_min_coverage','train_min_purity','plda_shrinkage','vbx_loop_probability'):
        if not 0<=getattr(args,key)<=1:
            p.error(f'{key} must be in [0,1]')
    if args.min_references>args.references or args.min_reference_seconds>args.max_reference_seconds or args.min_cluster_seconds>args.max_cluster_seconds:
        p.error('Invalid reference/cluster limits')
    if any(not 0<=v<=1 for v in args.probability_grid+args.gain_grid) or any(not 0<v<=2 for v in args.cluster_threshold_grid):
        p.error('Probability/gain grids must be in [0,1]; cosine distance thresholds in (0,2]')
    with threadpool_limits(limits=args.threads):
        if args.command=='train':
            return train(args)
        return evaluate(args) if args.command=='evaluate' else predict(args)


if __name__=='__main__':
    main()
