"""Recompute and verify the common-population human audit and seed bootstrap."""
import json
from collections import Counter

import numpy as np

from paired_check import key, read_data, root_argument


def weighted_rate(rows, multiplicities):
    weights = [r['weight'] * multiplicities[r['seed']] for r in rows]
    return sum(w for r, w in zip(rows, weights) if r['event']) / sum(weights)


def jointly_resample(arms, draws, rng_seed):
    seeds = sorted({r['seed'] for rows in arms.values() for r in rows})
    strata = {name: {r['stratum'] for r in rows} for name, rows in arms.items()}
    rng = np.random.default_rng(rng_seed)
    results = []
    for _ in range(draws):
        counts = Counter(rng.choice(seeds, len(seeds)))
        present = {name: {r['stratum'] for r in rows if counts[r['seed']]}
                   for name, rows in arms.items()}
        if present != strata:
            continue
        injected = weighted_rate(arms['injected'], counts)
        placebo = weighted_rate(arms['placebo'], counts)
        results.append([injected, placebo, injected - placebo])
    if not results:
        raise ValueError('no bootstrap draws retained all sampled strata')
    limits = np.quantile(results, [.025, .975], axis=0).T.tolist()
    return dict(draws=draws, valid=len(results), missing_strata=draws - len(results),
                rng_seed=rng_seed, seed_clusters=len(seeds),
                ci95=dict(zip(('injected', 'placebo', 'injected_minus_placebo'), limits)))


def analyze(root):
    # read_data verifies the input hashes before joining the labels.
    audit, original, reference, population, n_excluded = read_data(root)
    arms = {"injected": [], "placebo": []}
    sampled_keys = {name: set() for name in arms}
    exclusions = Counter()
    for arm, data in audit.items():
        for row in data:
            if not row["eligible"]:
                assert arm == "placebo"
                exclusions[row["stratum"], row["human"]] += 1
                continue
            sampled_keys[arm].add(key(row))
            arms[arm].append(dict(seed=row["seed_id"], stratum=row["stratum"], event=row["human"]))

    estimates = {}
    for name, rows in arms.items():
        counts = Counter(r['stratum'] for r in rows)
        events = Counter(r['stratum'] for r in rows if r['event'])
        if set(counts) != set(population[name]):
            raise ValueError('eligible audit sample omits a target stratum')
        for row in rows:
            stratum = row['stratum']
            row['weight'] = population[name][stratum] / counts[stratum]
        estimates[name] = dict(
            rate=weighted_rate(rows, Counter({r['seed']: 1 for r in rows})),
            sample_n=len(rows), sample_human_events=sum(events.values()),
            seed_clusters=len({r['seed'] for r in rows}),
            strata=[dict(stratum=stratum, population_n=population[name][stratum],
                         sample_n=counts[stratum], sample_human_events=events[stratum])
                    for stratum in sorted(counts)])
    if not np.isclose(estimates['injected']['rate'],
                      original['results']['injected_open7/Hunyuan']['human_rate_range'][0],
                      rtol=0, atol=1e-12):
        raise ValueError('common-domain injection rate differs from its original estimate')

    bootstrap = jointly_resample(arms, draws=2000, rng_seed=20260923)
    return dict(
        status='post_hoc_common_domain_sensitivity',
        eligible_pair_models=sum(population["injected"].values()),
        open_weight_models=len({k[0] for k in population["injected"]}),
        diagnostic_pair_models_excluded=n_excluded, arm_sample_overlap=len(
            sampled_keys['injected'] & sampled_keys['placebo']),
        placebo_sample_exclusions=[dict(stratum=stratum, human_event=event, sample_n=count)
                                   for (stratum, event), count in sorted(exclusions.items())],
        rates=estimates,
        injected_minus_placebo=estimates['injected']['rate'] - estimates['placebo']['rate'],
        bootstrap=bootstrap,
    ), reference


def verify_output(computed, expected, field="result"):
    """Verify counts, strata, rates and interval endpoints against the saved report."""
    if isinstance(computed, dict):
        for k, value in computed.items():
            verify_output(value, expected[k], f"{field}.{k}")
    elif isinstance(computed, (list, tuple)):
        if len(computed) != len(expected):
            raise ValueError(f"Unexpected length in {field}")
        for i, value in enumerate(computed):
            verify_output(value, expected[i], f"{field}[{i}]")
    elif isinstance(computed, float):
        if not np.isclose(computed, expected, rtol=0, atol=1e-12):
            raise ValueError(f"Numeric mismatch in {field}")
    elif computed != expected:
        raise ValueError(f"Mismatch in {field}")


if __name__ == "__main__":
    result, reference = analyze(root_argument(__doc__))
    verify_output(result, reference)
    result["matches_archived_report"] = True
    print(json.dumps(result, indent=2, allow_nan=False))
