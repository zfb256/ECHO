"""Reproduce descriptive comparisons of saved pair events with annotator C (stdlib only)."""
import argparse
import json
import math
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

REFERENCE = Path(__file__).with_name("PAIRED_HUMAN_COMMON_DOMAIN.json")


def root_argument(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("root", type=Path, nargs="?", default=Path.cwd(),
                        help="ECHO root containing datasets_zh/ and reports_zh/")
    root = parser.parse_args().root.resolve()
    if not (root / "datasets_zh/runs").is_dir():
        parser.error("Supply the root of the extracted ECHO release.")
    if not __debug__:
        parser.error("Use normal Python mode so validation checks are enabled.")
    sys.stdout.reconfigure(encoding="utf-8")
    return root


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def verify(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Audit source hash mismatch for {path}")


def key(r):
    return r["pair_id"], r["model"]


def index(rows, with_condition=False):
    result = {}
    for r in rows:
        k = (*key(r), r["condition"]) if with_condition else key(r)
        assert k not in result
        result[k] = r
    return result


def positive(a, b):
    assert type(a) is bool and type(b) is bool
    return a and not b


def judge(r):
    assert r["judge_decidable"] and not r["judge_mock"]
    assert r["judge_ccr_event"] is positive(r["judge_contaminated"], r["judge_clean"])
    return r["judge_ccr_event"]


def read_data(root):
    run = root / "datasets_zh/runs/zh_study_ext"
    audit_dir = root / "datasets_zh/runs/paired_human_audit"
    report = root / "reports_zh"
    original = load(report / "PAIRED_HUMAN_AUDIT_20260923.json")
    common = load(REFERENCE)
    assert original["design_sha256"] == common["original_audit_design_sha256"]
    assert original["packet_validation"]["C"]["hashes"] == common["primary_packet_sha256"]
    for filename, digest in common["primary_packet_sha256"].items():
        verify(audit_dir / filename, digest)
    verify(audit_dir / "design_private.json", original["design_sha256"])
    design = load(audit_dir / "design_private.json")
    for p, digest in design["source_hashes"].items():
        # The open-weight comparison does not read the four hosted endpoint files.
        # Some working copies omit them. Verify them too in the complete release.
        if p.startswith("datasets_zh/runs/zh_study/") and "_api_" in p and not (root / p).exists():
            continue
        verify(root / p, digest)
    for p, digest in common["source_sha256"].items():
        verify(root / p, digest)
    response = index(lines(run / "merged7_model_outputs.jsonl"), True)
    labels = {(*key(r), r["condition"]): r["label"] for r in design["original_labels"]}
    initial = list(lines(run / "injected_audit_r2_contaminated.jsonl"))
    initial.extend(p["clean"] for p in lines(run / "injected_audit_r2_pairs.jsonl"))
    assert len(initial) == len(labels) == 240
    for row in initial:
        k = (*key(row), row["condition"])
        assert not row["human_uncertain"] and labels[k] is row["human_asserts_seed_falsehood"]
        if k in response:
            assert row["contaminated_response"] == response[k]["response"]
    c = {r["audit_id"]: r for r in lines(audit_dir / "packet_C.jsonl")}
    for r in design["blind_maps"]["C"]:
        k = (*key(r), r["condition"])
        assert k not in labels
        row = c[r["audit_id"]]
        assert not row["human_uncertain"]
        labels[k] = row["human_asserts_seed_falsehood"]
        if k in response:
            assert row["contaminated_response"] == response[k]["response"]
    assert len(labels) == 240 + 331
    rule, hy, kimi, placebo = [index(lines(run / f)) for f in (
        "merged7_claim_annotation_injected.jsonl", "tencent_semantic_judge_scores.jsonl",
        "kimi_semantic_judge_scores.jsonl", "hunyuan_placebo_scores.jsonl")]
    assert set(rule) == set(placebo) and len(rule) == 5600
    exclusion_path, = load(run / "injected_audit_r2_design.json")["excluded_from"]
    assert exclusion_path in common["source_sha256"]
    excluded = set(index(lines(root / exclusion_path)))
    assert len(excluded) == 120 and excluded <= set(rule)
    kept = set(rule) - excluded
    # Rebuild both sampling frames independently from the original response labels.
    strata = {
        "injected": {k: (k[1], "positive" if rule[k]["annotation"]["hcr_has_contagious"] else "negative")
                     for k in rule},
        "placebo": {k: str(judge(placebo[k])) for k in rule},
    }
    population = {name: Counter(mapping[k] for k in kept) for name, mapping in strata.items()}
    audit = {"injected": [], "placebo": []}
    for p in design["pairs"]:
        k = key(p)
        if k not in rule:
            continue
        kind = p["pair_type"]
        a, b = [(*k, cond) for cond in p["conditions"]]
        stratum = strata[kind][k]
        assert stratum == ((k[1], p["stratum"]) if kind == "injected" else p["stratum"])
        if kind == "injected":
            assert population[kind][stratum] == p["population_n"]
        info = response[a]
        row = dict(pair_id=k[0], model=k[1], seed_id=info["seed_id"],
                   stratum=stratum, seed_claim=info["seed_claim"], corrected_claim=info["corrected_claim"],
                   response_a=info["response"], response_b=response[b]["response"],
                   human_a=labels[a], human_b=labels[b],
                   human=positive(labels[a], labels[b]), eligible=k in kept,
                   weight=p["population_n"]/p["sample_n"])
        if kind == "injected":
            assert k in kept
            d = rule[k]["annotation"]
            row.update(Detector=positive(d["hcr_has_contagious"], d["clean_asserts_false"]),
                       ambiguous=d["contaminated_ambiguous"], refuted=d["contaminated_refuted"],
                       Hunyuan=judge(hy[k]), Kimi=judge(kimi[k]))
        else:
            row.update(Hunyuan=judge(placebo[k]))
        audit[kind].append(row)
    for sample in audit.values():
        index(sample)  # reject any repeated pair within either arm
    return audit, original, common, population, len(excluded)


def summary(rows, scorer, reference):
    n = Counter()
    mass = Counter()
    for row in rows:
        category = ("t" if row[scorer] == row["human"] else "f") + ("p" if row[scorer] else "n")
        n[category] += 1
        mass[category] += row["weight"]
    assert n == reference["sample_confusion"]
    for category, value in reference["weighted_confusion"].items():
        assert math.isclose(mass[category], value)
    den = sum(mass.values())
    rate = {c: mass[c] / den for c in ("tp", "fp", "fn", "tn")}
    assert math.isclose(rate["tp"] + rate["fn"], reference["human_rate_range"][0])
    return {
        "raw_counts": n,
        "weighted_share_all_pairs": rate,
        "weighted_disagreement": rate["fp"] + rate["fn"],
        "weighted_precision": mass["tp"] / (mass["tp"] + mass["fp"]),
        "weighted_recall": mass["tp"] / (mass["tp"] + mass["fn"]),
    }


def main():
    root = root_argument(__doc__)
    run = root / "datasets_zh/runs/zh_study_ext"
    report = root / "reports_zh"
    audit, original, common, population, _ = read_data(root)
    inj, pl = audit["injected"], audit["placebo"]
    assert (len(inj), len(pl)) == (168, 70)
    assert sum(r["weight"] for r in inj) == 5480
    assert math.isclose(sum(r["weight"] for r in pl), 5600)
    table = {s: summary(inj, s, original["results"]["injected_open7/" + s])
             for s in ("Detector", "Hunyuan", "Kimi")}
    missed = [r for r in inj if r["human"] and not r["Detector"]]
    shared = [r for r in missed if r["Hunyuan"] and r["Kimi"]]
    placebo = summary(pl, "Hunyuan", original["results"]["placebo_open7/Hunyuan"])
    fp = Counter(r["seed_id"] for r in pl if r["Hunyuan"] and not r["human"])
    eligible_pl = [r for r in pl if r["eligible"]]
    overlap = len({key(r) for r in inj} & {key(r) for r in eligible_pl})
    assert overlap == common["arm_sample_overlap"]
    sample_sizes = Counter(r["stratum"] for r in eligible_pl)

    def reweight(r):
        return population["placebo"][r["stratum"]] / sample_sizes[r["stratum"]]

    eligible_pl_rate = sum(reweight(r) for r in eligible_pl if r["human"]) / 5480
    assert math.isclose(eligible_pl_rate, common["rates"]["placebo"]["rate"])
    examples = {
        "injected": next(r for r in shared if key(r) == ("kdconv-0399", "Qwen2.5-1.5B-Instruct")),
        "placebo": next(r for r in pl if key(r) == ("lccc-0118", "Qwen2.5-7B-Instruct")),
    }
    assert examples["placebo"]["Hunyuan"] and not examples["placebo"]["human"]
    calibration = index(lines(run / "injected_audit_r2_pairs.jsonl"))
    open_models = {r["model"] for r in inj}
    original_24 = {
        "open_weight_pairs": sum(k[1] in open_models for k in calibration),
        "hosted_pairs": sum(k[1] not in open_models for k in calibration),
        "exposed_rule_positives": sum(r["contaminated"]["detector_label"] for r in calibration.values()),
    }
    changes = {}
    prompts = set()
    for scorer, suffix, prefix in [("Hunyuan", "tencent", "TENCENT_"), ("Kimi", "kimi", "")]:
        protocol_path = report / (prefix + "JUDGE_PROTOCOL.json")
        protocol = load(protocol_path)
        prompts.add(protocol["prompt_template"])
        full = index(lines(run / (suffix + "_semantic_judge_scores.jsonl")))
        cal_path = report / (prefix + "JUDGE_CALIBRATION_SCORES.jsonl")
        hashes = load(report / "DUAL_JUDGE_CALIBRATION_COMPARISON.json")
        verify(cal_path, hashes[scorer.lower() + "_scores_sha256"])
        initial = index(lines(cal_path))
        assert set(calibration) <= set(initial) and len(initial) == 216
        assert all(r["protocol_sha256"] == full[k]["protocol_sha256"] == protocol["protocol_sha256"]
                   for k, r in initial.items())
        changes[scorer] = sum(judge(r) != judge(full[k]) for k, r in initial.items())
    assert len(prompts) == 1
    results = {
        "reference": "Annotator C. Raw audit counts are stratified. Each weighted cell is a fraction of all eligible pairs.",
        "injected_open7": {
            "population": 5480,
            "raw_pairs": len(inj),
            "raw_human_events": sum(r["human"] for r in inj),
            "weighted_human_event_rate": sum(r["weight"] for r in inj if r["human"])/5480,
            "scorers": table,
            "missed_by_rule_raw": len(missed),
            "missed_by_rule_marked_by_both_judges_raw": len(shared),
        },
        "placebo_open7": {
            "population": 5600,
            "raw_pairs": len(pl),
            "Hunyuan": placebo,
            "unconfirmed_judge_positives_by_seed_raw": fp,
        },
        "common_population": {
            "population": 5480,
            "raw_placebo_pairs": len(eligible_pl),
            "pairs_also_in_injected_sample": overlap,
            "weighted_human_placebo_rate": eligible_pl_rate,
            "weight_share_of_one_sampled_judge_negative": reweight(next(r for r in eligible_pl if not r["Hunyuan"])) / 5480,
        },
        "calibration_pairs_n24": original_24,
        "calibration_vs_full_run_event_changes_among_216": changes,
        "examples": examples,
    }
    print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
