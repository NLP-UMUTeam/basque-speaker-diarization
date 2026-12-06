#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate RTTMs with the official Euskorpora scoring toolkit.

Setup (Linux/WSL recommended; Python dependencies and Perl required):
    git clone https://github.com/euskorpora/diarization-challenge.git
    pip install -r diarization-challenge/requirements.txt
Usage:
    python evaluate_diarization.py --hyp-dir predictions --ref-dir references \
        --uem all.uem --challenge-repo diarization-challenge

Recording IDs come from RTTM contents, not filenames. An absent hypothesis
is scored as missing speech, rather than silently removing the recording.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import warnings
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hyp-dir', type=Path, required=True)
    parser.add_argument('--ref-dir', type=Path, required=True)
    parser.add_argument('--uem', '-u', type=Path, required=True,
                        help='Official all.uem for the evaluated partition.')
    parser.add_argument('--challenge-repo', type=Path,
                        default=Path(__file__).resolve().parent / 'diarization-challenge')
    parser.add_argument('--output-dir', type=Path, default=Path('diarization_metrics'))
    parser.add_argument('--recursive', action='store_true')
    parser.add_argument('--exclude-suffix', action='append', default=['_exclusive'])
    parser.add_argument('--ref-suffix', default='_ref', help='Legacy option; filenames no longer determine recording IDs.')
    parser.add_argument('--hyp-suffix', default='', help='Legacy option; filenames no longer determine recording IDs.')
    parser.add_argument('--strict', action='store_true', help='Fail on missing hypotheses or IDs outside UEM.')
    parser.add_argument('--collar', type=float, default=0.25)
    parser.add_argument('--skip-overlap', '--ignore_overlaps', action='store_true')
    parser.add_argument('--non-official', action='store_true',
                        help='Allow collar/overlap settings that differ from the challenge.')
    args = parser.parse_args(argv)
    if not math.isfinite(args.collar) or args.collar < 0:
        parser.error('--collar must be a finite nonnegative number.')
    if not args.non_official and (args.collar != 0.25 or args.skip_overlap):
        parser.error('Official scoring requires --collar 0.25 and overlaps included. Use --non-official for experiments.')
    return args


def collect_rttm(directory, recursive=False, excluded_suffixes=()):
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    paths = sorted(directory.rglob('*.rttm') if recursive else directory.glob('*.rttm'))
    paths = [p.resolve() for p in paths
             if not any(s and p.stem.endswith(s) for s in excluded_suffixes)]
    if not paths:
        raise ValueError(f'No RTTM files found in {directory}')
    return paths


def load_turns(paths, turn_class):
    turns, owners = [], {}
    for path in paths:
        ids = set()
        for number, raw in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
            fields = raw.split()
            if not fields or raw.lstrip().startswith('#') or fields[0] == 'SPKR-INFO':
                continue
            prefix = f'{path}:{number}'
            if len(fields) != 10 or fields[0] != 'SPEAKER' or fields[2] != '1':
                raise ValueError(f'{prefix}: expected 10 SPEAKER fields with channel 1.')
            start, duration = float(fields[3]), float(fields[4])
            if (not math.isfinite(start) or not math.isfinite(duration)
                    or not math.isfinite(start + duration) or start < 0 or duration <= 0):
                raise ValueError(f'{prefix}: invalid onset/duration.')
            if fields[7] in {'NA', '<NA>'}:
                raise ValueError(f'{prefix}: invalid speaker label.')
            ids.add(fields[1])
            turns.append(turn_class(start, dur=duration, speaker_id=fields[7], file_id=fields[1]))
        for recording in ids:
            if recording in owners:
                raise ValueError(f'Duplicate recording ID {recording!r} in {owners[recording]} and {path}')
            owners[recording] = path
    return turns, set(owners)


def score_row(scores):
    return {'item': scores.file_id,
            'diarization_error_rate_pct': float(scores.der),
            'jaccard_error_rate_pct': float(scores.jer)}


def main(argv=None):
    args = parse_args(argv)
    repo = args.challenge_repo.resolve()
    if not (repo / 'scorelib' / 'score.py').is_file():
        raise RuntimeError(f'Official toolkit missing in {repo}. Clone https://github.com/euskorpora/diarization-challenge and specify --challenge-repo.')
    if not shutil.which('perl'):
        raise RuntimeError('NIST DER requires Perl. Run this script in Linux/WSL with Perl installed, as recommended by the challenge.')
    sys.path.insert(0, str(repo))
    from scorelib.score import score
    from scorelib.turn import Turn, trim_turns, merge_turns
    from scorelib.uem import load_uem

    ref_paths = collect_rttm(args.ref_dir, args.recursive)
    hyp_paths = collect_rttm(args.hyp_dir, args.recursive, args.exclude_suffix)
    ref_turns, ref_ids = load_turns(ref_paths, Turn)
    hyp_turns, hyp_ids = load_turns(hyp_paths, Turn)
    # Validate the challenge's single-channel UEM before official parsing.
    for number, raw in enumerate(args.uem.read_text(encoding='utf-8').splitlines(), 1):
        fields = raw.split()
        if not fields:
            continue
        if len(fields) != 4 or fields[1] != '1':
            raise ValueError(f'{args.uem}:{number}: expected FILE_ID 1 START END.')
        start, end = float(fields[2]), float(fields[3])
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ValueError(f'{args.uem}:{number}: invalid scoring region.')
    uem = load_uem(str(args.uem.resolve()))
    if not uem:
        raise ValueError('UEM contains no evaluation regions.')
    expected = set(uem)
    missing_ref = sorted(expected - ref_ids)
    missing_hyp = sorted(expected - hyp_ids)
    extra_ref = sorted(ref_ids - expected)
    extra_hyp = sorted(hyp_ids - expected)
    if missing_ref:
        raise ValueError(f'Reference annotations missing for UEM recordings: {missing_ref}')
    if args.strict and (missing_hyp or extra_ref or extra_hyp):
        raise ValueError(f'ID mismatch: missing hypotheses={missing_hyp}, extra references={extra_ref}, extra hypotheses={extra_hyp}')
    if missing_hyp:
        warnings.warn(f'Missing hypotheses scored as empty: {missing_hyp}')
    if extra_ref or extra_hyp:
        warnings.warn(f'IDs outside UEM ignored: references={extra_ref}, hypotheses={extra_hyp}')

    # Same preprocessing, frame step and metric aggregation as official score.py.
    references = merge_turns(trim_turns(ref_turns, uem))
    hypotheses = merge_turns(trim_turns(hyp_turns, uem))
    file_scores, global_scores = score(
        references, hypotheses, uem, step=0.010, jer_min_ref_dur=0.0,
        collar=args.collar, ignore_overlaps=args.skip_overlap)
    rows = [score_row(s) for s in sorted(file_scores, key=lambda s: s.file_id)]
    total = score_row(global_scores)
    total['item'] = 'TOTAL'
    print(f"{'item':<36} {'DER %':>10} {'JER %':>10}")
    for row in rows + [total]:
        print(f"{row['item']:<36} {row['diarization_error_rate_pct']:>10.2f} {row['jaccard_error_rate_pct']:>10.2f}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / 'diarization_metrics.csv'
    json_path = args.output_dir / 'diarization_metrics.json'
    with csv_path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(total))
        writer.writeheader()
        writer.writerows(rows + [total])
    payload = {
        'configuration': {'hyp_dir': str(args.hyp_dir.resolve()),
                          'ref_dir': str(args.ref_dir.resolve()),
                          'uem': str(args.uem.resolve()), 'challenge_repo': str(repo),
                          'backend': 'euskorpora/diarization-challenge scorelib (NIST DER)',
                          'collar_seconds': args.collar, 'skip_overlap': args.skip_overlap,
                          'jer_step_seconds': 0.010,
                          'official_protocol': args.collar == 0.25 and not args.skip_overlap},
        'items': rows, 'total': total, 'missing_hypothesis': missing_hyp,
        'missing_reference': missing_ref, 'extra_reference': extra_ref,
        'extra_hypothesis': extra_hyp}
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'CSV: {csv_path}\nJSON: {json_path}')


if __name__ == '__main__':
    main()
