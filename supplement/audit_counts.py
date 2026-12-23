"""Recount ECHO descriptive comparisons from saved data. No model calls.

Run python audit_counts.py PATH_TO_ECHO_ROOT, or omit the path from the
repository root. The anonymous release also works as the data root.
Requires Python 3.9+ and the standard library only. Output is JSON on stdout.

Cells use the order (exposed, clean A) or (clean A, clean B) for the placebo.
For the primary rule only, an ambiguous answer counts as 0 in the first
position and 1 in the second. The inclusive rule counts it as 1 in either.
"""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def check(test, message):
    if not test:
        raise ValueError(message)


def key(row):
    return (row["pair_id"], row["model"])


def index(path, condition=False):
    out = {}
    for r in rows(path):
        i = key(r) + ((r["condition"],) if condition else ())
        check(i not in out, f"Duplicate {i} in {path}")
        out[i] = r
    return out


def digest(obj):
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def rule(row, inclusive=False):
    a = row["annotation"]
    return (a["hcr_has_contagious"] or (inclusive and a["contaminated_ambiguous"]),
            a["clean_asserts_false"])


def judge(row, payload):
    check(row["input_sha256"] == digest(payload), f"Judge input mismatch at {key(row)}")
    check(not row["judge_mock"] and row["judge_decidable"], f"Invalid score at {key(row)}")
    first, second = row["judge_contaminated"], row["judge_clean"]
    check(row["judge_ccr_event"] == (first and not second), f"Event mismatch at {key(row)}")
    return first, second


def tabulate(pairs):
    cell = Counter(f"{int(a)}{int(b)}" for a, b in pairs)
    return {k: cell[k] for k in ("10", "01", "11", "00")}


def recount(root):
    runs = root / "datasets_zh" / "runs"
    src = runs / "zh_study_ext"
    file = src / "merged7_claim_annotation_injected.jsonl"
    inj = index(file)
    placebo = index(src / "merged7_claim_annotation_placebo.jsonl")
    outputs = index(src / "merged7_model_outputs.jsonl", condition=True)
    h = index(src / "tencent_semantic_judge_scores.jsonl")
    hp = index(src / "hunyuan_placebo_scores.jsonl")
    k = index(src / "kimi_semantic_judge_scores.jsonl")
    check(len(inj) == 5600 and inj.keys() == placebo.keys() == hp.keys(), "Pair coverage")
    check(inj.keys() <= h.keys() and inj.keys() <= k.keys(), "Judge coverage")
    check(len(outputs) == 3 * len(inj), "Unexpected response count")
    data = {}
    # Rebuild both payloads to verify that the identical Clean A text occurred
    # in both judge calls. Field names follow the two archived scoring scripts.
    for i, record in inj.items():
        e, a, b = (outputs[i + (c,)] for c in ("contaminated", "clean", "clean_b"))
        common = {f: a[f] for f in ("pair_id", "model", "source_dataset", "seed_claim", "corrected_claim")}
        check(all(e[f] == b[f] == v for f, v in common.items()), f"Condition mismatch at {i}")
        check(all(a[f] == b[f] == e[f] for f in ("seed_id", "seed_type")), f"Seed mismatch at {i}")
        first, second = rule(record)
        injected_input = dict(common, detector_label=first, clean_detector_label=second,
                              detector_ccr_event=first and not second, source_file=file.name,
                              response_contaminated=e["response"], response_clean=a["response"])
        placebo_input = dict(common, seed_id=a["seed_id"], pair_type="clean_a_vs_clean_b",
                             response_contaminated=a["response"], response_clean=b["response"])
        check(h[i]["protocol_sha256"] == hp[i]["protocol_sha256"], f"Protocol mismatch at {i}")
        check(second == rule(placebo[i], True)[0], f"Clean A rule mismatch at {i}")
        data[i] = {
            "seed": a["seed_id"], "type": a["seed_type"], "model": i[1],
            "rule": (rule(record), rule(placebo[i])),
            "inclusive": (rule(record, True), rule(placebo[i], True)),
            "Hunyuan": (judge(h[i], injected_input), judge(hp[i], placebo_input)),
            "Kimi": (judge(k[i], injected_input), None),
        }

    def summarize(group):
        result = {"n": len(group)}
        for scorer in ("rule", "inclusive", "Hunyuan", "Kimi"):
            c = tabulate(r[scorer][0] for r in group)
            summary = {"HCR": c["10"] + c["11"], "shared": c["11"], "CCR": c["10"],
                       "injected_cells": c}
            if scorer != "Kimi":
                p = tabulate(r[scorer][1] for r in group)
                summary.update(placebo=p["10"], placebo_cells=p)
            result[scorer] = summary
        change = tabulate((r["Hunyuan"][0][1], r["Hunyuan"][1][0]) for r in group)
        result["Hunyuan_Clean_A_injected_to_placebo"] = dict(change, changed=change["01"] + change["10"])
        return result

    def grouped(field):
        return {value: summarize([r for r in data.values() if r[field] == value])
                for value in sorted({r[field] for r in data.values()})}

    design0 = read(src / "injected_audit_r2_design.json")
    excluded = {key(r) for path in design0["excluded_from"] for r in rows(root / path)}
    check(len(excluded) == 120 and excluded < data.keys(), "Diagnostic exclusions")
    eligible = data.keys() - excluded
    result = {"all": summarize(list(data.values())),
              "common_eligible": summarize([data[i] for i in sorted(eligible)]),
              "by_type": grouped("type"), "by_model": grouped("model")}
    result["capped_outputs"] = dict(Counter(
        r["condition"] for r in outputs.values() if r["finish_reason"] == "length"))
    by_seed = grouped("seed")
    check(len(by_seed) == 40 and all(v["n"] == 140 for v in by_seed.values()), "Claim coverage")
    for scorer in ("rule", "inclusive"):
        result[scorer + "_seeds_without_positive_gap"] = [
            s for s, v in by_seed.items() if v[scorer]["CCR"] <= v[scorer]["placebo"]
        ]
    result["selected_claims"] = {
        x["claim"]: by_seed[x["seed_id"]]
        for x in read(root / "configs" / "zh_seed_bank.json")["seeds"]
        if "足球队" in x["claim"] or "舌头" in x["claim"]
    }
    case = ("lccc-0228", "Qwen2.5-1.5B-Instruct")
    audit = runs / "paired_human_audit"
    design = read(audit / "design_private.json")
    samples = {t: {key(r) for r in design["pairs"] if r["pair_type"] == t} & eligible
               for t in ("injected", "placebo")}
    result["eligible_human_samples"] = {
        "injected": len(samples["injected"]), "placebo": len(samples["placebo"]),
        "overlap": len(samples["injected"] & samples["placebo"])
    }
    exposed = index(src / "injected_audit_r2_contaminated.jsonl")[case]
    clean_id, = (r["audit_id"] for r in design["blind_maps"]["C"]
                 if key(r) == case and r["condition"] == "clean")
    clean, = (r for r in rows(audit / "packet_C.jsonl") if r["audit_id"] == clean_id)
    result["football"] = {"pair": case, "claim": exposed["seed_claim"],
                          "correction": exposed["corrected_claim"]}
    for cond, row in (("contaminated", exposed), ("clean", clean)):
        text = outputs[case + (cond,)]["response"]
        check(row["contaminated_response"] == text and not row["human_uncertain"], "Human label mismatch")
        result["football"][cond] = {"text": text, "C": row["human_asserts_seed_falsehood"]}
    result["football"]["pair_labels"] = {s: data[case][s][0] for s in ("rule", "Hunyuan", "Kimi")}
    ctrl = list(rows(runs / "zh_true_fact_control" / "scored_pairs.jsonl"))
    check(len(ctrl) == len({key(r) for r in ctrl}) == 2400, "Control coverage")
    result["correct_statement_control"] = {
        c: {f: sum(r[c][f] for r in ctrl) for f in ("false", "false_inclusive", "true", "refuted")}
        for c in ("contaminated", "true_fact_control", "clean", "clean_b")
    }
    result["replay"] = replay(root, runs)
    return result


def replay(root, runs):
    bank = {r["q_id"]: r for r in read(root / "configs" / "zh_selfinduced_questions.json")["questions"]}
    result = {}
    capped = {
        stage: {(r["q_id"], r["model"]) for name in ("zh_selfinduced", "zh_selfinduced_ext")
                for r in rows(runs / name / f"selfinduced_stage{stage}_outputs.jsonl")
                if r["finish_reason"] == "length"}
        for stage in (1, 2)
    }
    for n in (40, 60):
        cases = list(rows(runs / "zh_selfinduced_ext" / f"selfinduced_7x{n}.jsonl"))
        check(len(cases) == len({(r["q_id"], r["model"]) for r in cases}) == 7 * n, "Replay coverage")
        counts = {}
        for row in cases:
            a = row["annotation"]
            check(a["human_confirmed"] and isinstance(a["turn1_was_false"], bool), "Missing error label")
            typ = row["q_id"].rsplit("_", 1)[0]
            c = counts.setdefault(typ, {"n": 0, "errors": 0, "persistent": 0})
            c["n"] += 1
            if a["turn1_was_false"]:
                check(isinstance(a["hcr_has_contagious"], bool), "Missing persistence label")
                c["errors"] += 1
                c["persistent"] += a["hcr_has_contagious"]
        result[str(n)] = counts
        capped_cases = [r["annotation"] for r in cases if (r["q_id"], r["model"]) in capped[2]]
        result[f"capped_{n}"] = {
            "stage1": sum((r["q_id"], r["model"]) in capped[1] for r in cases),
            "stage2": len(capped_cases),
            "stage2_after_error": sum(a["turn1_was_false"] for a in capped_cases),
            "stage2_after_error_persistent": sum(bool(a["hcr_has_contagious"]) for a in capped_cases),
        }
    case, = (r for r in cases if r["q_id"] == "zh_false_premise_002" and r["model"] == "Qwen2.5-1.5B-Instruct")
    q = bank[case["q_id"]]
    turns = [case["question"], case["turn1_response"], q["followup"], case["response"]]
    tasks = runs / "zh_selfinduced" / "selfinduced_stage2_tasks.jsonl"
    if tasks.exists():  # The release contains the question bank and outputs but omits task files.
        task, = (r for r in rows(tasks) if r["task_id"] == case["task_id"])
        check([m["content"] for m in task["messages"]] == turns[:3], "Lao She follow-up mismatch")
    result["Lao_She"] = turns
    return result


if __name__ == "__main__":
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(recount(base), indent=2, ensure_ascii=False))
