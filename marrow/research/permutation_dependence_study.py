"""Stress-test row-wise permutation under dependent episode histories."""

import argparse
import json

import numpy as np
from scipy.stats import binomtest

from marrow.research.information_gain_selection_study import (
    ALPHA,
    FEATURE_COUNT,
    SAMPLE_SIZE,
    _permutation_pvalue,
)

PERSISTENCE = 0.85
PILOT_REPLICATIONS = 200
PILOT_PERMUTATIONS = 199
PILOT_SEED_OFFSET = 500_000
CONFIRMATORY_REPLICATIONS = 1000
CONFIRMATORY_PERMUTATIONS = 999
CONFIRMATORY_SEED_OFFSET = 2_000_000
CONFIRMATORY_PERMUTATION_SEED_OFFSET = 3_000_000


def _generate_null_data(seed, dependent):
    generator = np.random.default_rng(seed)
    if not dependent:
        return (
            generator.integers(
                0, 2, size=(SAMPLE_SIZE, FEATURE_COUNT), dtype=np.int8,
            ),
            generator.integers(0, 2, size=SAMPLE_SIZE, dtype=np.int8),
        )

    features = np.empty((SAMPLE_SIZE, FEATURE_COUNT), dtype=np.int8)
    labels = np.empty(SAMPLE_SIZE, dtype=np.int8)
    features[0] = generator.integers(0, 2, FEATURE_COUNT, dtype=np.int8)
    labels[0] = generator.integers(0, 2, dtype=np.int8)
    for index in range(1, SAMPLE_SIZE):
        features[index] = np.where(
            generator.random(FEATURE_COUNT) < PERSISTENCE,
            features[index - 1],
            1 - features[index - 1],
        )
        labels[index] = (
            labels[index - 1]
            if generator.random() < PERSISTENCE
            else 1 - labels[index - 1]
        )
    return features, labels


def _summarize(rejections, pvalues):
    interval = binomtest(rejections, len(pvalues)).proportion_ci(
        confidence_level=0.95,
        method="wilson",
    )
    return {
        "rejections": rejections,
        "replications": len(pvalues),
        "rate": rejections / len(pvalues),
        "ci95_wilson": [float(interval.low), float(interval.high)],
        "minimum_pvalue": min(pvalues),
        "median_pvalue": float(np.median(pvalues)),
    }


def _run_condition(
    dependent,
    seed_offset,
    permutation_seed_offset,
    replications,
    n_resamples,
):
    pvalues = []
    for replication in range(replications):
        seed = seed_offset + replication
        features, labels = _generate_null_data(seed, dependent)
        pvalues.append(_permutation_pvalue(
            features,
            labels,
            seed=permutation_seed_offset + replication,
            n_resamples=n_resamples,
        ))
    return _summarize(
        sum(pvalue <= ALPHA for pvalue in pvalues),
        pvalues,
    )


def run_study(phase):
    if phase == "pilot":
        replications = PILOT_REPLICATIONS
        n_resamples = PILOT_PERMUTATIONS
        seed_offset = PILOT_SEED_OFFSET
        permutation_seed_offset = 700_000
    elif phase == "confirmatory":
        replications = CONFIRMATORY_REPLICATIONS
        n_resamples = CONFIRMATORY_PERMUTATIONS
        seed_offset = CONFIRMATORY_SEED_OFFSET
        permutation_seed_offset = CONFIRMATORY_PERMUTATION_SEED_OFFSET
    else:
        raise ValueError("phase must be 'pilot' or 'confirmatory'")

    iid = _run_condition(
        False,
        seed_offset,
        permutation_seed_offset,
        replications,
        n_resamples,
    )
    dependent = _run_condition(
        True,
        seed_offset,
        permutation_seed_offset,
        replications,
        n_resamples,
    )
    iid_interval = iid["ci95_wilson"]
    dependent_interval = dependent["ci95_wilson"]
    criteria = {
        "iid_interval_contains_alpha": (
            iid_interval[0] <= ALPHA <= iid_interval[1]
        ),
        "dependent_interval_lower_exceeds_alpha": dependent_interval[0] > ALPHA,
    }
    return {
        "phase": phase,
        "configuration": {
            "training_episodes": SAMPLE_SIZE,
            "binary_features": FEATURE_COUNT,
            "markov_persistence": PERSISTENCE,
            "permutation_resamples": n_resamples,
            "alpha": ALPHA,
            "replications_per_condition": replications,
            "seed_offset": seed_offset,
            "permutation_seed_offset": permutation_seed_offset,
        },
        "cases": {
            "iid_null": iid,
            "independent_markov_null": dependent,
        },
        "criteria": criteria,
        "dependence_inflation_demonstrated": all(criteria.values()),
        "production_change_recommended": False,
        "limits": (
            "One synthetic independent-Markov regime only; does not establish "
            "a generally valid correction or apply to real MARROW histories."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "confirmatory"))
    args = parser.parse_args(argv)
    print(json.dumps(run_study(args.phase), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
