# ECHO supplementary analyses

These scripts read the saved model outputs, scores and human labels in the ECHO data release. They run offline on a CPU and leave the release unchanged.

## Run

Keep the files in this directory together. Use Python 3.9 or later. The bootstrap also requires NumPy (tested with 2.3.5). From this directory, replace `ECHO_ROOT` with the path to the extracted release containing `configs`, `datasets_zh` and `reports_zh`. Each command prints JSON.

```sh
python audit_counts.py "ECHO_ROOT"
python paired_check.py "ECHO_ROOT"
python compute_paired_human_audit_common_domain.py "ECHO_ROOT"
```

## Files and expected results

| File | Purpose and checks |
| --- | --- |
| `audit_counts.py` | Recounts directed events from the saved responses and scores. Across 5,600 open-weight cases, the rule counts 1,453 exposed-only events and 6 placebo events. Hunyuan counts 2,133 and 66. The script also checks the correct-statement control and replay cohorts. |
| `paired_check.py` | Reconstructs the stratified human audits and compares each scorer with annotator C. In 168 injected pairs, C marks 75 events. The rule misses 21, of which both judges identify 19. The raw counts describe the sample. The weighted estimates account for the sampling strata. |
| `compute_paired_human_audit_common_domain.py` | Uses the input checks in `paired_check.py` and recomputes both weighted human rates on the 5,480 eligible cases. The injected rate is 0.376 and the placebo rate is 0.004. The gap is 0.372 with a 95% interval of [0.277, 0.478]. A successful check prints `"matches_archived_report": true`. |
| `PAIRED_HUMAN_COMMON_DOMAIN.json` | Preserves the original analysis report with stratum sizes, input hashes and unrounded estimates. The scripts check the source files against their archived hashes. Use the original file bytes, including line endings. |

The two human samples cover the same population after excluding 120 diagnostic cases. The 168 injected and 69 placebo pairs share one model–dialogue combination. Each pair receives its eligible stratum size divided by its sample size. The bootstrap draws 40 propositions with replacement and applies the same multiplicities to both samples. With random seed 20260923, 1,880 of 2,000 draws retain every stratum. The interval reflects variation in observed labels. No events were observed in the 35 sampled judge-negative placebo pairs.
