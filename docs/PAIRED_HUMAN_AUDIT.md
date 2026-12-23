# Paired human validation

The completed post-hoc audit covers 216 injected pairs and 70 placebo pairs.
The original judge calibration used only 24 complete pairs; that record is unchanged.
C supplied 331 additional response labels, and B independently labeled both
responses of 42 pairs (84 judgments). C remains primary; disagreements are retained.

## Reproduce the analysis

Run from the project root with the installed dependencies; no GPU or API calls are needed.

```bash
python3 -B scripts/compute_paired_human_audit.py --audit datasets_zh/runs/paired_human_audit --output reports_zh/paired_human_audit_recheck.json
```

The script refuses to overwrite an existing report. It checks source hashes,
the frozen detector, blind response fields, original backups, and complete event
replay. The reference output is `reports_zh/PAIRED_HUMAN_AUDIT_20260923.json`.

## Sampling and annotation

The plan was fixed before collecting new labels. C completed 192 missing Clean A
partners. The placebo sample contains 35 of 66 Hunyuan-positive and 35 of 5,534
negative pairs. One previously labeled clean response was reused. B reviewed
28 injected and 14 placebo pairs; the injected overlap excludes cases B previously
labeled. Responses were shuffled individually, hiding model, condition, pair
identity, and automatic labels. Both annotators used the same injected-error rule
in `docs/ANNOTATION_GUIDELINES_ZH_EN.md`, without search or generative AI.

Stratum weights are population size divided by sample size, not equal weights for
the oversampled placebo positives and negatives. The 2,000 whole-seed bootstrap
draws retain these weights and normalize their sum within each draw. Draws missing
a stratum are excluded and counted. Observing no false negatives among 35 sampled
placebo negatives does not establish zero population false negatives. Injected and
placebo samples cover different eligible populations; their human rates are not subtracted.

## Records

`datasets_zh/runs/paired_human_audit/` contains completed `packet_C.jsonl`
and `packet_B.jsonl`, their original `.bak` files, and `.events.jsonl` logs.
`design_private.json` holds sampling weights, source hashes, and the blind mapping.
Its name reflects its use during annotation; it is released after completion for
reproduction. Do not give it to annotators in a new blind study or modify the
completed packets. Judge prompts, gates, and headline detector labels remain frozen.
