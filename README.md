# ECHO: Controlled Measurement of Hallucination Contagion in Chinese Multi-Turn Dialogue

The study evaluates seven open-weight models and two hosted endpoints. Hunyuan
and Kimi are semantic judges, not evaluated subjects. The frozen rule supplies
headline labels; human audits and semantic scoring assess measurement validity.

## Contents

- `configs/`: verified proposition/question banks and experiment settings.
- `scripts/`, `lib/`, `auto_labeling/`: generation, annotation, and analysis code.
- `datasets_zh/runs/`: saved outputs, labels, and provenance records.
- `reports_zh/`: results and frozen judge protocols.
- `docs/ANNOTATION_GUIDELINES_ZH_EN.md`: bilingual annotation instructions.
- `docs/PAIRED_HUMAN_AUDIT.md`: paired validation protocol and reproduction command.
- `tests/`: offline checks, including synthetic API calls.

## Where to start

| Question | File under `reports_zh/` |
|---|---|
| Main seven-model results | `zh_full_metrics_7models.json` |
| Hosted replications | `zh_api_deepseek_metrics.json` / `zh_api_doubao_metrics.json` |
| Placebo and ambiguity sensitivity | `ccr_estimand_robustness_7models.json` |
| Held-out detector coverage | `injected_recall_human_audit_r2_open7.json` |
| Expanded paired human validation | `PAIRED_HUMAN_AUDIT_20260923.json` |
| Self-induced primary and expanded cohorts | `selfinduced_u4_results.json` |
| Full semantic-judge comparison | `DUAL_JUDGE_FULL_COMPARISON.json` |
| Semantic placebo / correct-statement control | `HUNYUAN_PLACEBO_SUMMARY.json` / `TRUE_FACT_CONTROL_SUMMARY.json` |

Unsuffixed five-model reports and diagnostic audits are historical records,
not substitutes for the seven-model results. Versioned execution-failure files
document protocol amendments; they are not final judge labels. Additional
analysis scripts are retained for provenance and are not a required run order.

## Recompute the seven-model contrast

```bash
python3 scripts/compute_ccr_estimand_robustness.py \
  --injected datasets_zh/runs/zh_study_ext/merged7_claim_annotation_injected.jsonl \
  --placebo datasets_zh/runs/zh_study_ext/merged7_claim_annotation_placebo.jsonl \
  --output reports_zh/ccr_recheck.json
```

The manuscript is distributed separately, not inside this directory.

## Reproduce Figure 3

The plotted estimates and intervals are in `reports_zh/per_model_gap_ci.json`.
Recompute them from saved labels, then generate the forest plot:

```bash
python3 scripts/compute_per_model_gap_ci.py
python3 scripts/make_fig_forest.py
```

These commands require no GPU or API calls. The plotting script creates
`paper/figures/fig_forest.pdf` and `.png`; the manuscript is not included.

## Recompute paired human validation

```bash
python3 scripts/compute_paired_human_audit.py --output reports_zh/paired_human_audit_recheck.json
```

The completed audit covers 216 injected pairs and 70 placebo pairs, with 42 pairs
independently reviewed by a second annotator. The script checks packet hashes and
event logs before weighted analysis; it requires no GPU or API calls.
See `docs/PAIRED_HUMAN_AUDIT.md` for the sampling protocol and retained records.

## Environment

Run commands from this directory. Install dependencies with
`python3 -m pip install -r requirements.txt` in a virtual
environment. Local runs used an NVIDIA A800-SXM4-40GB GPU. Exact backend versions
and model hashes are in the run manifests. API generation requires credentials
supplied through environment variables; no credentials are distributed.
Saved-result inspection and the command above require no GPU or API calls.

## Offline tests

```bash
python3 -B -m unittest discover -s tests -p 'test_*.py'
```

The API smoke test uses synthetic inputs with `--mock` and verifies resume
without duplicate outputs; it makes no API calls. Tests check retained KdConv
prompts and verify that LCCC prompts are withheld. The stage-1 task-binding test
is skipped because generation-task files are not distributed.

## Anonymous distribution

The anonymous export omits the paper, figures, model weights, credentials,
caches, private working notes, and raw dialogue datasets. LCCC dialogue prompts are withheld because
the upstream dataset is restricted to research use. Source locators identify
the upstream rows; saved output records retain task and model hashes.
Export exclusions and any file transformations are recorded in
`EXPORT_MANIFEST.json`; original run hashes are historical provenance, not hashes
of transformed release files. Generation requires restoring the omitted inputs.

Third-party licenses and citations remain applicable. See the manuscript's
Ethics Statement for data-use restrictions and AI-assistance disclosure.
