#!/usr/bin/env python3
"""Late fusion of an existing semantic expert and a trained acoustic scores expert.

calibrate learns an acoustic acceptance gate from train-only OOF candidate scores.
It does not learn semantic reliability: no train ASR/semantic predictions needed.
evaluate/predict freeze both the scores bundle and the gate. See README_ENSEMBLE.md.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
import csv
import json
import math
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import rerank_supervised_pipeline as core

SCHEMA = 1
STAGES = ('baseline', 'semantic', 'scores', 'ensemble_union',
          'ensemble_consensus', 'ensemble_gated')


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def scores_bundle(directory):
    path = Path(directory) / 'scores.json'
    bundle = load_json(path)
    model = bundle.get('model', {})
    if (model.get('schema') != core.SCHEMA or model.get('stage') != 'scores'
            or model.get('feature_names') != list(core.SCORE_FEATURES)
            or not model.get('available')):
        raise ValueError(f'{path}: an available trained scores model with the current 21 features is required')
    if not model.get('training_uris'):
        raise ValueError(f'{path}: missing training membership; use a model produced by train')
    return path, bundle


def core_args(args, bundle):
    values = ['evaluate', '--memory-dir', str(args.memory_dir),
              '--output-dir', str(args.output_dir), '--stages', 'baseline,scores']
    result = core.parser().parse_args(values)
    for key, value in bundle['parameters'].items():
        if not hasattr(result, key):
            raise ValueError(f'Unsupported saved scores parameter: {key}')
        setattr(result, key, value)
    for key in ('ref_dir', 'uem', 'collar', 'ignore_overlap', 'regularization_c',
                'train_min_coverage', 'train_min_purity', 'threads'):
        if hasattr(args, key):
            setattr(result, key, getattr(args, key))
    return result


def build_recordings(args, bundle):
    settings = core_args(args, bundle)
    recordings = core.load_recordings(settings)
    for recording in recordings:
        core.make_dataset(recording, 'scores', settings)
    return recordings, settings


def validate_membership(recordings, bundle, *, training):
    actual = {r.uri for r in recordings}
    declared = set(bundle['model']['training_uris'])
    if training and actual != declared:
        raise ValueError('Calibration memories must exactly match scores-model training URIs; '
                         f'missing={sorted(declared-actual)}, extra={sorted(actual-declared)}')
    if not training and actual & declared:
        raise ValueError(f'Prediction/evaluation contains scores-model training recordings: {sorted(actual & declared)}')


def all_candidate_predictions(recording, model):
    """Use the existing feature/model path, retaining all per-candidate outputs."""
    return core.predict_groups(recording, 'scores', model)


def gate_observations(recordings, gold, predictions):
    """Each possible non-baseline proposal gets equal weight within its turn.

    These are possible acoustic proposals, not observed semantic train proposals.
    Gold is used for the utility target only. Dividing by alternatives prevents
    recordings/turns with larger candidate sets from getting extra proposal mass.
    """
    observations = []
    for recording in recordings:
        context = gold[recording.uri]
        for prediction in predictions[recording.uri]:
            i = prediction['row']
            row = recording.rows[i]
            stats = context.row_stats[i]
            if stats['single'] <= 0:
                continue
            base = row['baseline_speaker']
            candidates = prediction['candidates']
            probabilities = prediction['probabilities']
            baseline_probability = probabilities[candidates.index(base)]
            alternatives = [j for j, s in enumerate(candidates) if s != base]
            for j in alternatives:
                speaker = candidates[j]
                target_gain = (stats['cooc'].get(context.baseline_mapping.get(speaker), 0.)
                               - stats['cooc'].get(context.baseline_mapping.get(base), 0.))
                observations.append(dict(uri=recording.uri, id=row['id'], candidate=speaker,
                    probability=probabilities[j], gain=probabilities[j]-baseline_probability,
                    target_gain_seconds=target_gain, weight=1./len(alternatives)))
    return observations


def select_gate(observations, probability_grid, gain_grid):
    best = dict(enabled=False, expected_gain_seconds=0., weighted_acceptances=0.)
    best_key = (0., 0.)
    for minimum in probability_grid:
        for gain in gain_grid:
            accepted = [r for r in observations if r['probability'] >= minimum and r['gain'] >= gain]
            utility = sum(r['weight']*r['target_gain_seconds'] for r in accepted)
            mass = sum(r['weight'] for r in accepted)
            key = (round(utility, 8), -round(mass, 8))
            if key > best_key:
                best_key = key
                best = dict(enabled=True, min_probability=minimum, min_gain=gain,
                            expected_gain_seconds=utility, weighted_acceptances=mass)
    return best


def calibrate(args):
    bundle_path, bundle = scores_bundle(args.models_dir)
    recordings, settings = build_recordings(args, bundle)
    validate_membership(recordings, bundle, training=True)
    if len(recordings) < 2:
        raise ValueError('At least two train recordings are needed for OOF calibration')
    uem = core.read_uem(args.uem)
    gold = {r.uri: core.make_gold(r, settings, uem) for r in recordings}
    # Detect stale memories or different training hyperparameters before using
    # cloned OOF experts as surrogates for the supplied final scores expert.
    reproduced = core.fit_reranker(recordings, gold, 'scores', settings)
    for key in ('mean', 'scale', 'coefficients', 'intercept'):
        if (not reproduced.get('available')
                or not np.allclose(reproduced.get(key), bundle['model'].get(key), atol=1e-5, rtol=1e-4)):
            raise ValueError('Cannot reproduce supplied scores model. Use the same memory, RTTM/UEM, '
                             'training filters and --regularization-c as its original training; '
                             'refusing to calibrate a different model')
    oof, folds = core.inner_predictions(recordings, gold, 'scores', settings)
    unavailable = [fold['validation_uri'] for fold in folds if not fold['available']]
    if unavailable:
        raise ValueError(f'Insufficient classes in OOF training folds: {unavailable}')
    observations = gate_observations(recordings, gold, oof)
    policy = select_gate(observations, args.probability_grid, args.gain_grid)
    output = core.prepare_output(args.output_dir)
    artifact = dict(schema=SCHEMA, method='train_oof_acoustic_support_gate',
        scores_sha256=core.sha256(bundle_path), training_uris=sorted(r.uri for r in recordings),
        feature_names=list(core.SCORE_FEATURES), policy=policy, folds=folds,
        probability_grid=args.probability_grid, gain_grid=args.gain_grid,
        fitting=dict(regularization_c=args.regularization_c,
                     train_min_coverage=args.train_min_coverage, train_min_purity=args.train_min_purity,
                     collar=args.collar, ignore_overlap=args.ignore_overlap),
        provenance=[dict(uri=r.uri, memory_sha256=core.sha256(r.path),
                         reference_sha256=core.sha256(core.find_reference(args.ref_dir, r.uri))) for r in recordings],
        uem_sha256=core.sha256(args.uem),
        limitations=['No semantic train outputs were supplied. Gate utility averages over all eligible acoustic proposals.',
                     'OOF utility selects the gate; it is not held-out ensemble DER or an estimate of semantic-expert reliability.'])
    core.save_json(output/'gate.json', artifact)
    core.save_csv(output/'candidate_calibration.csv', observations)
    print(f'Saved train-only acoustic gate to {output / "gate.json"}: {policy}', flush=True)
    return artifact


def semantic_payloads(directory, expected):
    found = {}
    for path in sorted(Path(directory).rglob('*.json')):
        payload = load_json(path)
        if not isinstance(payload, dict) or not isinstance(payload.get('segments'), list):
            continue
        uri = payload.get('uri')
        if uri not in expected:
            continue
        if uri in found:
            raise ValueError(f'Multiple semantic diagnostics for {uri}: {found[uri][0]}, {path}')
        if not payload.get('semantic_model') or payload.get('rerank_mode') == 'baseline':
            raise ValueError(f'{path}: need actual semantic reranking output, not baseline-only extraction')
        if payload.get('fusion_config', {}).get('semantic_weight', 0.) <= 0:
            raise ValueError(f'{path}: semantic weight must be positive')
        found[uri] = (path, payload)
    if expected-set(found):
        raise FileNotFoundError(f'Missing semantic diagnostics for: {sorted(expected-set(found))}')
    identities = {json.dumps({k:p.get(k) for k in ('semantic_model','asr_model','fusion_config')}, sort_keys=True)
                  for _,p in found.values()}
    if len(identities) != 1:
        raise ValueError('Semantic outputs mix ASR/text models or fusion configurations')
    return found


def align_semantic(recording, path, payload, tolerance):
    """Match by time + original label, never JSON order or gold labels."""
    source = payload['segments']
    if len(source) != len(recording.rows):
        raise ValueError(f'{recording.uri}: different segmentation: memory={len(recording.rows)}, semantic={len(source)}')
    if set(payload.get('speakers', [])) != set(recording.bank['speakers']):
        raise ValueError(f'{recording.uri}: different speaker labels; regenerate from the same pyannote baseline')
    ordering = sorted(range(len(source)), key=lambda i:source[i]['start'])
    starts = [source[i]['start'] for i in ordering]
    used, aligned = set(), []
    maximum_score_difference = 0.
    for row in recording.rows:
        matches = [ordering[k] for k in range(bisect_left(starts,row['start']-tolerance),
                                               bisect_right(starts,row['start']+tolerance))
                   if ordering[k] not in used
                   and abs(source[ordering[k]]['end']-row['end']) <= tolerance
                   and source[ordering[k]]['baseline_speaker'] == row['baseline_speaker']]
        if len(matches) != 1:
            raise ValueError(f'{recording.uri}/{row["id"]}: cannot uniquely align semantic turn by interval and baseline '
                             f'({len(matches)} matches). Use the same segments and speaker labels in both experts')
        index = matches[0]
        item = source[index]
        used.add(index)
        if item.get('final_speaker') not in recording.bank['speakers']:
            raise ValueError(f'{path}: unknown final speaker')
        for key in ('semantic_scores','temporal_scores','fusion_scores','audio_scores'):
            values = item.get(key, {})
            if (not isinstance(values, dict) or not set(values) <= set(recording.bank['speakers'])
                    or any(not isinstance(v,(int,float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in values.values())):
                raise ValueError(f'{path}: invalid {key}')
        if set(item.get('audio_scores',{})) != set(row['audio_scores']):
            raise ValueError(f'{path}: missing acoustic scores needed to audit source alignment')
        maximum_score_difference = max(maximum_score_difference,
            max(abs(item['audio_scores'][s]-v) for s,v in row['audio_scores'].items()))
        aligned.append(item)
    return aligned, dict(uri=recording.uri, semantic_json=str(path), semantic_sha256=core.sha256(path),
                         memory_sha256=core.sha256(recording.path), turns=len(aligned),
                         maximum_acoustic_score_difference=maximum_score_difference)


def check_existing_scores(directory, recording, labels, tolerance):
    """Check actual RTTMs, not just a manifest claiming model membership."""
    path = Path(directory)/'rttm'/'scores'/(recording.uri+'.rttm')
    expected = core.union_speaker_segments(recording.segments(labels))
    actual = core.union_speaker_segments(core.read_rttm(path, recording.uri))
    if len(actual) != len(expected) or any(a[2] != b[2] or abs(a[0]-b[0]) > tolerance or abs(a[1]-b[1]) > tolerance
                                         for a,b in zip(actual,expected)):
        raise ValueError(f'{path}: predictions differ from the supplied scores model/memory. '
                         'Use the matching frozen train model and dev memory')
    return dict(path=str(path), sha256=core.sha256(path))


def combine(recording, semantic, predictions, score_labels, gate):
    by_row = {p['row']:p for p in predictions}
    reasons = recording.datasets['scores'][1]
    labels = {stage:[] for stage in STAGES}
    decisions = []
    for i, (row, sem, score_label) in enumerate(zip(recording.rows, semantic, score_labels)):
        base, proposal = row['baseline_speaker'], sem['final_speaker']
        p = by_row.get(i)
        probabilities = dict(zip(p['candidates'],p['probabilities'])) if p else {}
        eligible = reasons[i] == 'eligible' and p is not None
        valid_semantic_proposal = eligible and proposal in probabilities
        union = proposal if valid_semantic_proposal and proposal != base else score_label
        consensus = proposal if valid_semantic_proposal and proposal == score_label else base
        gated, reason = score_label, 'scores_fallback'
        probability = probabilities.get(proposal)
        gain = probability-probabilities[base] if probability is not None else None
        if proposal == score_label:
            reason = 'experts_agree'
        elif proposal == base:
            reason = 'semantic_keeps_baseline'
        elif not valid_semantic_proposal:
            reason = reasons[i] if not eligible else 'semantic_outside_acoustic_candidates'
        elif not gate.get('enabled'):
            reason = 'gate_disabled_on_train'
        elif probability >= gate['min_probability'] and gain >= gate['min_gain']:
            gated, reason = proposal, 'semantic_verified_by_scores'
        else:
            reason = 'semantic_rejected_by_gate'
        choices = dict(baseline=base,semantic=proposal,scores=score_label,
                       ensemble_union=union,ensemble_consensus=consensus,ensemble_gated=gated)
        for stage,label in choices.items():
            labels[stage].append(label)
        decisions.append(dict(uri=recording.uri,id=row['id'],start=row['start'],end=row['end'],
            **choices,disagreement=proposal!=score_label,eligibility=reasons[i],
            reason=reason,semantic_candidate_probability=probability,semantic_candidate_gain=gain,
            candidate_probabilities=json.dumps(probabilities,sort_keys=True)))
    return labels, decisions


def summarize(metrics):
    baseline = {r['uri']:r for r in metrics if r['stage']=='baseline'}
    result = {}
    for stage in STAGES:
        rows = [r for r in metrics if r['stage']==stage]
        total = sum(r['total_speaker_seconds'] for r in rows)
        error = sum(r['error_seconds'] for r in rows)
        result[stage] = dict(recordings=len(rows),micro_der_percent=100*error/total if total else None,
            paired_baseline_der_percent=100*sum(baseline[r['uri']]['error_seconds'] for r in rows)/total if total else None,
            error_reduction_seconds=sum(baseline[r['uri']]['error_seconds'] for r in rows)-error)
    return result


def run_inference(args):
    bundle_path, bundle = scores_bundle(args.models_dir)
    gate_artifact = load_json(args.gate)
    if (gate_artifact.get('schema') != SCHEMA or gate_artifact.get('method') != 'train_oof_acoustic_support_gate'
            or gate_artifact.get('scores_sha256') != core.sha256(bundle_path)):
        raise ValueError('Gate belongs to another scores model or has an unsupported schema')
    if set(gate_artifact.get('training_uris',[])) != set(bundle['model']['training_uris']):
        raise ValueError('Gate and scores model have different training membership')
    recordings, settings = build_recordings(args, bundle)
    validate_membership(recordings, bundle, training=False)
    payloads = semantic_payloads(args.semantic_dir,{r.uri for r in recordings})
    prepared = []
    for recording in recordings:
        path,payload = payloads[recording.uri]
        aligned,audit = align_semantic(recording,path,payload,args.alignment_tolerance)
        predictions = all_candidate_predictions(recording,bundle['model'])
        score_labels = core.apply_policy(recording,predictions,bundle['policy'])
        if args.scores_results_dir:
            audit['existing_scores'] = check_existing_scores(args.scores_results_dir,recording,score_labels,args.alignment_tolerance)
        labels,decisions = combine(recording,aligned,predictions,score_labels,gate_artifact['policy'])
        prepared.append((recording,labels,decisions,audit))
    # Gold is read only after every decision has been made by frozen inference.
    gold = {}
    if args.command == 'evaluate':
        uem = core.read_uem(args.uem)
        gold = {r.uri:core.make_gold(r,settings,uem) for r in recordings}
    output = core.prepare_output(args.output_dir)
    metrics,audits = [],[]
    for recording,labels,decisions,audit in prepared:
        for stage in STAGES:
            core.write_rttm(output/'rttm'/stage/(recording.uri+'.rttm'),recording,labels[stage])
            if gold:
                score = core.score_der(gold[recording.uri].reference,recording.segments(labels[stage]),gold[recording.uri].regions)
                metrics.append(core.metric_row(recording,stage,score,labels=labels[stage]))
        core.save_csv(output/'decisions'/(recording.uri+'.csv'),decisions)
        audit['disagreements'] = sum(r['disagreement'] for r in decisions)
        audit['semantic_verified'] = sum(r['reason']=='semantic_verified_by_scores' for r in decisions)
        audits.append(audit)
    summary = dict(schema=SCHEMA,method='late_decision_fusion_with_train_oof_acoustic_gate',
        stages=list(STAGES),metrics=summarize(metrics) if metrics else {},
        training_uris=gate_artifact['training_uris'],evaluation_uris=[r.uri for r in recordings],
        scores_sha256=core.sha256(bundle_path),gate_sha256=core.sha256(args.gate),gate=gate_artifact['policy'],
        sources=audits,protocol=dict(fitting_on_evaluation_data=False,policy_tuning_on_evaluation_data=False,
            scoring='internal interval DER; official NIST DER/JER must be computed separately',
            collar_total_width_seconds=args.collar,ignore_overlap=args.ignore_overlap),
        limitations=gate_artifact['limitations'])
    core.save_csv(output/'metrics.csv',metrics)
    core.save_json(output/'summary.json',summary)
    core.print_summary(summary['metrics'])
    print(f'Saved ensemble RTTMs and decisions to {output}',flush=True)
    return summary


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('calibrate','evaluate','predict'))
    p.add_argument('--memory-dir',type=Path,required=True)
    p.add_argument('--models-dir',type=Path,required=True,help='Existing train_fit/models containing scores.json')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--semantic-dir',type=Path,help='Existing semantic reranking JSON/RTTM results')
    p.add_argument('--scores-results-dir',type=Path,help='Optional existing dev_eval, checked against regenerated scores RTTMs')
    p.add_argument('--gate',type=Path,help='Frozen gate.json from calibrate')
    p.add_argument('--ref-dir',type=Path)
    p.add_argument('--uem',type=Path)
    p.add_argument('--collar',type=float,default=0.,help='Internal scorer total collar width, not official NIST convention')
    p.add_argument('--ignore-overlap',action='store_true')
    p.add_argument('--alignment-tolerance',type=float,default=1e-4)
    p.add_argument('--regularization-c',type=float,default=1.,help='Must match original scores training')
    p.add_argument('--train-min-coverage',type=float,default=.8)
    p.add_argument('--train-min-purity',type=float,default=.9)
    p.add_argument('--probability-grid',type=core.float_grid,default=[.5,.65,.8,.9])
    p.add_argument('--gain-grid',type=core.float_grid,default=[.0,.02,.05,.1,.2,.3])
    p.add_argument('--threads',type=int,default=1)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.command in ('calibrate','evaluate') and (not args.ref_dir or not args.uem):
        p.error('calibrate/evaluate require --ref-dir and --uem')
    if args.command != 'calibrate' and (not args.semantic_dir or not args.gate):
        p.error('evaluate/predict require --semantic-dir and --gate')
    if args.command == 'calibrate' and (args.semantic_dir or args.scores_results_dir or args.gate):
        p.error('calibrate uses train memories and RTTM/UEM; do not supply evaluation outputs or an existing gate')
    if args.command == 'predict' and (args.ref_dir or args.uem):
        p.error('predict uses no reference RTTM/UEM')
    if (args.threads < 1 or not math.isfinite(args.regularization_c) or args.regularization_c <= 0
            or not math.isfinite(args.collar) or args.collar < 0
            or not math.isfinite(args.alignment_tolerance) or not 0 < args.alignment_tolerance <= .01
            or not all(0 <= v <= 1 for v in [args.train_min_coverage,args.train_min_purity,*args.probability_grid,*args.gain_grid])):
        p.error('Invalid numeric limits or thresholds')
    with threadpool_limits(limits=args.threads):
        return calibrate(args) if args.command == 'calibrate' else run_inference(args)


if __name__ == '__main__':
    main()
