"""Validate returned blind packets and summarize weighted pair-event agreement."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from prepare_paired_human_audit import ROOT, RUN, index
from prepare_injected_audit_r2 import blind_row_sha256, MUTABLE_HUMAN_FIELDS, verify_detector_freeze
from compute_agreement import cohen_kappa
from config import resolve_project_path
from jsonl import read_jsonl
from manifest import file_sha256


def validate_packet(folder, who, design):
    path = folder / f'packet_{who}.jsonl'
    backup = path.with_suffix('.jsonl.bak')
    log = path.with_suffix('.jsonl.events.jsonl')
    if file_sha256(backup) != design['packet_hashes'][who]:
        raise ValueError(f'{who}: original packet hash mismatch')
    rows, replay = list(read_jsonl(path)), list(read_jsonl(backup))
    events = list(read_jsonl(log))
    for event in events:
        i = event['row_index']
        if type(i) is not int or not 0 <= i < len(replay):
            raise ValueError('invalid event row index')
        row = replay[i]
        patch, before = event['patch'], event['before_values']
        if (event['audit_id'] != row['audit_id'] or not set(patch) <= MUTABLE_HUMAN_FIELDS
                or set(before) != set(patch) or any(row.get(k) != v for k, v in before.items())):
            raise ValueError('event history mismatch')
        row.update(patch)
    if replay != rows:
        raise ValueError('event replay does not reproduce returned packet')
    by_id = {r['audit_id']: r for r in rows}
    mapping = design['blind_maps'][who]
    if len(by_id) != len(rows) or set(by_id) != {r['audit_id'] for r in mapping}:
        raise ValueError('blind packet ID mismatch')
    labels = {}
    for entry in mapping:
        row = by_id[entry['audit_id']]
        if blind_row_sha256(row) != entry['blind_row_sha256']:
            raise ValueError('annotator-visible content changed')
        value, uncertain = row['human_asserts_seed_falsehood'], row['human_uncertain']
        if not ((type(value) is bool and uncertain is False) or (value is None and uncertain is True)):
            raise ValueError('unfilled or invalid human label')
        key = (entry['pair_id'], entry['model'], entry['condition'])
        if key in labels:
            raise ValueError('duplicate human response')
        labels[key] = value
    return labels, dict(rows=len(rows), events=len(events), event_replay_matches=True,
                       hashes={p.name: file_sha256(p) for p in (path, backup, log)})


def pair_event(a, b):
    if a is False or b is True:
        return False
    return None if a is None or b is None else a and not b


def metrics(rows, weights=None):
    w = np.array(weights if weights is not None else [r['weight'] for r in rows], dtype=float)
    total = float(w.sum())
    human = [r['human'] for r in rows]
    predicted = [r['predicted'] for r in rows]
    comparable = [a is not None and b is not None for a, b in zip(human, predicted)]
    def mass(mask):
        return float(w[np.array(mask, dtype=bool)].sum())
    conf = {name: mass([h is target and p is prediction for h, p in zip(human, predicted)])
            for name, target, prediction in [('tp', True, True), ('fp', False, True),
                                             ('fn', True, False), ('tn', False, False)]}
    unknown = mass([not c for c in comparable])
    errors = conf['fp'] + conf['fn']
    positive = mass([h is True for h in human])
    human_unknown = mass([h is None for h in human])
    return dict(human_rate_range=[positive / total, (positive + human_unknown) / total],
                disagreement_range=[errors / total, (errors + unknown) / total],
                undecidable_mass=unknown / total, weighted_confusion=conf,
                precision=conf['tp'] / (conf['tp'] + conf['fp']) if conf['tp'] + conf['fp'] else None,
                recall=conf['tp'] / (conf['tp'] + conf['fn']) if conf['tp'] + conf['fn'] else None)


def summarize(rows, n_boot=2000, seed=20260923):
    result = metrics(rows)
    result['sample_n'] = len(rows)
    result['human_events'] = sum(r['human'] is True for r in rows)
    result['sample_confusion'] = dict(Counter(
        'undecidable' if r['human'] is None or r['predicted'] is None else
        'tp' if r['human'] and r['predicted'] else 'fp' if r['predicted'] else
        'fn' if r['human'] else 'tn' for r in rows))
    strata = {r['stratum'] for r in rows}
    seeds = sorted({r['seed_id'] for r in rows})
    rng = np.random.default_rng(seed)
    intervals = {k: [] for k in ('human_rate_range', 'disagreement_range')}
    missing = 0
    for _ in range(n_boot):
        counts = Counter(rng.choice(seeds, len(seeds)))
        active = [r for r in rows if counts[r['seed_id']]]
        if {r['stratum'] for r in active} != strata:
            missing += 1
            continue
        values = metrics(active, [r['weight'] * counts[r['seed_id']] for r in active])
        for k in intervals:
            intervals[k].append(values[k])
    result['bootstrap'] = dict(draws=n_boot, valid=n_boot-missing, missing_strata=missing,
        seed_clusters=len(seeds), rng_seed=seed,
        estimator='Fixed N_h/n_h weights; normalized weighted ratio in each whole-seed resample.',
        ci95={k: [float(np.quantile(v, .025, axis=0)[0]), float(np.quantile(v, .975, axis=0)[1])]
              if v else None for k, v in intervals.items()})
    return result


def analyze(folder):
    design_path = folder / 'design_private.json'
    design = json.loads(design_path.read_text())
    if verify_detector_freeze() != design['detector_freeze_sha256']:
        raise ValueError('detector freeze changed')
    for name, expected in design['source_hashes'].items():
        if file_sha256(ROOT / name) != expected:
            raise ValueError(f'source hash changed: {name}')
    if file_sha256(ROOT / 'scripts/prepare_paired_human_audit.py') != design['generator_sha256']:
        raise ValueError('packet generator changed')
    c, cv = validate_packet(folder, 'C', design)
    b, bv = validate_packet(folder, 'B', design)
    for r in design['original_labels']:
        key = (r['pair_id'], r['model'], r['condition'])
        if key in c:
            raise ValueError('new packet overwrites an original label')
        c[key] = r['label']
    def event(pair, labels):
        return pair_event(*(labels[(pair['pair_id'], pair['model'], condition)]
                            for condition in pair['conditions']))
    old_design = json.loads((ROOT / RUN / 'injected_audit_r2_design.json').read_text())
    outputs = {}
    detector = {}
    for ann, output in old_design['sources']:
        for r in read_jsonl(ROOT / output):
            key = (r['pair_id'], r['model'], r['condition'])
            if key in outputs:
                raise ValueError('duplicate saved generation')
            outputs[key] = r
        for r in read_jsonl(ROOT / ann):
            a = r['annotation']
            detector[(r['pair_id'], r['model'])] = a['hcr_has_contagious'] and not a['clean_asserts_false']
    scores = {name: index(list(read_jsonl(ROOT / RUN / path))) for name, path in
              [('Hunyuan', 'tencent_semantic_judge_scores.jsonl'),
               ('Kimi', 'kimi_semantic_judge_scores.jsonl'), ('Placebo', 'hunyuan_placebo_scores.jsonl')]}
    open_models = {r['model'] for r in design['pairs'] if r['pair_type'] == 'placebo'}
    results = {}
    for scope in ('injected_open7', 'injected_hosted', 'placebo_open7'):
        selected = [p for p in design['pairs'] if
                    (p['pair_type'] == 'placebo' if scope == 'placebo_open7' else
                     p['pair_type'] == 'injected' and (p['model'] in open_models) == (scope == 'injected_open7'))]
        for judge in (['Hunyuan'] if scope == 'placebo_open7' else ['Detector', 'Hunyuan', 'Kimi']):
            rows = []
            for p in selected:
                key = (p['pair_id'], p['model'])
                if judge == 'Detector':
                    prediction = detector[key]
                else:
                    score = scores['Placebo' if scope == 'placebo_open7' else judge][key]
                    if score['judge_mock']:
                        raise ValueError('mock judge score')
                    prediction = score['judge_ccr_event'] if score['judge_decidable'] else None
                rows.append(dict(human=event(p, c), predicted=prediction,
                    weight=p['population_n']/p['sample_n'],
                    stratum=p['stratum'] if scope == 'placebo_open7' else p['model'] + '/' + p['stratum'],
                    seed_id=outputs[(*key, p['conditions'][0])]['seed_id']))
            results[scope + '/' + judge] = summarize(rows)
    agreement = {}
    disagreements = []
    for scope in ('all', 'injected', 'placebo'):
        selected = [p for p in design['secondary_pairs'] if scope == 'all' or p['pair_type'] == scope]
        comparable = [(event(p, c), event(p, b)) for p in selected]
        known = [(x, y) for x, y in comparable if x is not None and y is not None]
        agreement[scope] = dict(n=len(selected), decidable=len(known),
            agreement=sum(x == y for x, y in known)/len(known) if known else None,
            kappa=cohen_kappa([int(x) for x, _ in known], [int(y) for _, y in known]) if known else None)
    for p in design['secondary_pairs']:
        if event(p, c) != event(p, b):
            disagreements.append(dict(pair_id=p['pair_id'], model=p['model'], pair_type=p['pair_type'],
                                      primary_event=event(p, c), secondary_event=event(p, b)))
    return dict(design_sha256=file_sha256(design_path), analysis_script_sha256=file_sha256(Path(__file__)),
        packet_validation=dict(C=cv, B=bv), results=results, agreement=agreement,
        disagreements=disagreements, original_labels_unchanged=True,
        limitations=[
            'Injected validation reuses original contaminated labels; it is not an entirely independent new sample.',
            'Injected and placebo eligible populations differ; their weighted human rates must not be subtracted.',
            'Bootstrap intervals describe observed seed variation; zero sampled false negatives do not establish zero population false negatives.',
            'B/C disagreements are retained; C remains primary. Neither judge was retuned.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', default='datasets_zh/runs/paired_human_audit_20260923')
    parser.add_argument('--output', default='reports_zh/PAIRED_HUMAN_AUDIT_20260923.json')
    args = parser.parse_args()
    output = resolve_project_path(args.output)
    if output.exists():
        raise SystemExit('refusing to overwrite an existing report')
    report = analyze(resolve_project_path(args.audit))
    with output.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))
