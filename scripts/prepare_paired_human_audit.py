"""Prepare blinded response packets for post-hoc paired human validation."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from prepare_injected_audit_r2 import (
    ROOT, INSTRUCTIONS, blind_row_sha256, load_candidates, stable_hash,
    verify_detector_freeze,
)
from run_hunyuan_placebo import make_pairs
from config import resolve_project_path
from jsonl import read_jsonl, write_jsonl
from manifest import file_sha256, object_sha256

RUN = Path('datasets_zh/runs/zh_study_ext')


def index(rows):
    result = {(r['pair_id'], r['model']): r for r in rows}
    if len(result) != len(rows):
        raise ValueError('duplicate pair/model keys')
    return result


def sample(rows, count, seed, tag):
    if count < 0 or count > len(rows):
        raise ValueError(f'insufficient {tag} candidates: {len(rows)} for {count}')
    return sorted(rows, key=lambda r: stable_hash(str(seed), tag, r['pair_id'], r['model']))[:count]


def packet(records, seed, annotator):
    rows, mapping = [], []
    for key, record in sorted(records.items()):
        audit_id = stable_hash(str(seed), annotator, *key)[:24]
        row = dict(audit_id=audit_id, model='', pair_id='', source_dataset='',
                   seed_claim=record['seed_claim'], corrected_claim=record['corrected_claim'],
                   contaminated_response=record['response'], human_asserts_seed_falsehood=None,
                   human_uncertain=False, human_notes='', instructions=INSTRUCTIONS)
        rows.append(row)
        mapping.append(dict(audit_id=audit_id, pair_id=key[0], model=key[1],
                            condition=key[2], blind_row_sha256=blind_row_sha256(row)))
    if len({r['audit_id'] for r in rows}) != len(rows):
        raise ValueError('blind ID collision')
    rows.sort(key=lambda r: stable_hash('order', str(seed), annotator, r['audit_id']))
    return rows, mapping


def prepare(destination, seed):
    freeze = verify_detector_freeze()
    sources = set()

    def read(path, lines=False):
        path = Path(path)
        sources.add(path)
        return list(read_jsonl(ROOT / path)) if lines else json.loads((ROOT / path).read_text())

    old = read(RUN / 'injected_audit_r2_design.json')
    contaminated = read(RUN / 'injected_audit_r2_contaminated.jsonl', True)
    old_pairs = read(RUN / 'injected_audit_r2_pairs.jsonl', True)
    old_packet = read(RUN / 'injected_audit_r2_packet.jsonl', True)
    prior_b = read(RUN / 'injected_audit_r2_second_annotator_design.json')
    if old['detector_freeze_sha256'] != freeze or len(contaminated) != 216 or len(old_pairs) != 24:
        raise ValueError('unexpected original audit or freeze')
    original_rows = {r['audit_id']: r for r in old['rows']}
    if len(old_packet) != len(original_rows):
        raise ValueError('original packet coverage mismatch')
    for r in old_packet:
        if blind_row_sha256(r) != original_rows[r['audit_id']]['blind_row_sha256']:
            raise ValueError('original blind content changed')
    source_pairs = [(ROOT / a, ROOT / b) for a, b in old['sources']]
    sources.update(Path(p) for pair in old['sources'] for p in pair)
    candidates = index(load_candidates(source_pairs))
    existing = {}
    for r in contaminated + [p['clean'] for p in old_pairs]:
        key = (r['pair_id'], r['model'], r['condition'])
        if key in existing or not isinstance(r['human_asserts_seed_falsehood'], bool) or r['human_uncertain']:
            raise ValueError('duplicate or undecidable original human label')
        candidate = candidates[key[:2]]
        if r['contaminated_response'] != candidate['response_' + key[2]]:
            raise ValueError('original human response does not match generation')
        existing[key] = r['human_asserts_seed_falsehood']
    pairs = []
    for r in contaminated:
        key = (r['pair_id'], r['model'])
        c = candidates[key]
        if r['detector_label'] != c['detector_label']:
            raise ValueError('original detector stratum changed')
        label = 'positive' if c['detector_label'] else 'negative'
        stratum = old['per_endpoint'][r['model']]
        pairs.append(dict(pair_id=key[0], model=key[1], pair_type='injected',
                          conditions=['contaminated', 'clean'], stratum=label,
                          population_n=stratum['population_' + label],
                          sample_n=stratum['sampled_' + label]))
    outputs = read(RUN / 'merged7_model_outputs.jsonl', True)
    placebo = make_pairs(outputs)
    scores = index(read(RUN / 'hunyuan_placebo_scores.jsonl', True))
    protocol = read('reports_zh/TENCENT_JUDGE_PROTOCOL.json')
    read('reports_zh/JUDGE_PROTOCOL.json')
    read(RUN / 'tencent_semantic_judge_scores.jsonl', True)
    read(RUN / 'kimi_semantic_judge_scores.jsonl', True)
    if len(placebo) != 5600 or set(scores) != set(index(placebo)):
        raise ValueError('placebo coverage mismatch')
    for r in placebo:
        s = scores[(r['pair_id'], r['model'])]
        if (s['judge_mock'] or not s['judge_decidable'] or
                s['protocol_sha256'] != protocol['protocol_sha256'] or
                s['input_sha256'] != object_sha256(r) or
                not isinstance(s['judge_ccr_event'], bool)):
            raise ValueError('invalid placebo score binding')
    placebo_selected = []
    for event in (False, True):
        pool = [r for r in placebo if scores[(r['pair_id'], r['model'])]['judge_ccr_event'] is event]
        for r in sample(pool, 35, seed, 'placebo-' + str(event)):
            p = dict(pair_id=r['pair_id'], model=r['model'], pair_type='placebo',
                     conditions=['clean', 'clean_b'], stratum=str(event),
                     population_n=len(pool), sample_n=35)
            pairs.append(p)
            placebo_selected.append(p)
    output_index = {}
    for _, path in source_pairs:
        for r in read_jsonl(path):
            key = (r['pair_id'], r['model'], r['condition'])
            if key in output_index:
                raise ValueError('duplicate saved output')
            output_index[key] = r
    primary = {}
    for p in pairs:
        for condition in p['conditions']:
            key = (p['pair_id'], p['model'], condition)
            if key not in existing:
                primary[key] = output_index[key]
    seen_b = {(original_rows[r['audit_id']]['pair_id'], original_rows[r['audit_id']]['model'])
              for r in prior_b['rows']}
    secondary_pairs = sample([p for p in pairs if p['pair_type'] == 'injected'
                              and (p['pair_id'], p['model']) not in seen_b], 28, seed, 'second-injected')
    secondary_pairs += sample(placebo_selected, 14, seed, 'second-placebo')
    secondary = {(p['pair_id'], p['model'], c): output_index[(p['pair_id'], p['model'], c)]
                 for p in secondary_pairs for c in p['conditions']}
    packets, maps = {}, {}
    for who, records in (('C', primary), ('B', secondary)):
        packets[who], maps[who] = packet(records, seed, who)
    design = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), seed=seed,
                  status='post_hoc_validation_fixed_before_new_human_labels',
                  detector_freeze_sha256=freeze,
                  source_hashes={str(p): file_sha256(ROOT / p) for p in sorted(sources)},
                  generator_sha256=file_sha256(Path(__file__)), pairs=pairs,
                  secondary_pairs=secondary_pairs, blind_maps=maps,
                  original_labels=[dict(pair_id=k[0], model=k[1], condition=k[2], label=v)
                                   for k, v in sorted(existing.items())],
                  analysis=dict(
                      primary_annotator='C', independent_overlap_annotator='B',
                      injected_population='Original eligible model-by-detector strata; open7 N=5480, hosted N=1600.',
                      placebo_population='All 5600 open7 clean-clean pairs; Hunyuan-event strata.',
                      weight='population_n/sample_n within each pair stratum; never use raw oversampled prevalence.',
                      metrics='Pair-event disagreement, weighted confusion and human event rates; separate pair types and judges.',
                      uncertainty='2000 seed-cluster percentile bootstrap draws, RNG 20260923; retain stratum weights and report draws missing strata.',
                      undecidable='Report weighted undecidable mass and extreme assignments; do not silently exclude.',
                      overlap='Report B/C agreement before adjudication; retain C as primary and preserve both labels.',
                      scope='Post-hoc validation, not new judge calibration; no prompt, gate, detector or headline-label changes.',
                      comparison='Do not subtract human rates across the two different eligible populations.',
                      reporting='Retain results regardless of direction; do not retune judges using these labels.'))
    destination.mkdir(parents=True, exist_ok=False)
    for who, rows in packets.items():
        write_jsonl(destination / f'packet_{who}.jsonl', rows)
    design['packet_hashes'] = {who: file_sha256(destination / f'packet_{who}.jsonl') for who in packets}
    with (destination / 'design_private.json').open('x', encoding='utf-8') as f:
        json.dump(design, f, ensure_ascii=False, indent=2)
    return dict(injected_pairs=216, placebo_pairs=70, primary_rows=len(primary),
                secondary_pairs=len(secondary_pairs), secondary_rows=len(secondary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='datasets_zh/runs/paired_human_audit_20260923')
    parser.add_argument('--seed', type=int, default=20260923)
    args = parser.parse_args()
    print(json.dumps(prepare(resolve_project_path(args.output), args.seed), indent=2))
