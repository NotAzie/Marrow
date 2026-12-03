"""Synthetic null and signal study for selected observational MI."""

import argparse
import json
import math
import statistics

import numpy as np
from scipy.stats import binomtest, permutation_test

SAMPLE_SIZE = 50
FEATURE_COUNT = 8
HOLDOUT_SIZE = 1000
PERMUTATIONS = 999
ALPHA = 0.05
PILOT_REPLICATIONS = 200
CONFIRMATORY_REPLICATIONS = 1000
CONFIRMATORY_SEED_OFFSET = 1_000_000


def _mutual_information_scores(features, labels, axis=-1):
    features = np.asarray(features)
    if features.ndim != 2 or not features.shape[0] or not features.shape[1]:
        raise ValueError("features must be a non-empty two-dimensional array")
    if np.any((features != 0) & (features != 1)):
        raise ValueError("features must be binary")

    labels = np.moveaxis(np.asarray(labels), axis, -1)
    sample_size = features.shape[0]
    if labels.shape[-1] != sample_size:
        raise ValueError("labels and features must have the same sample size")
    if np.any((labels != 0) & (labels != 1)):
        raise ValueError("labels must be binary")

    batch_shape = labels.shape[:-1]
    rows = labels.reshape(-1, sample_size).astype(np.int8, copy=False)
    feature_rows = features[None, :, :]
    label_rows = rows[:, :, None]
    scores = np.zeros((len(rows), features.shape[1]), dtype=float)

    for feature_value in (0, 1):
        feature_mask = feature_rows == feature_value
        feature_counts = np.broadcast_to(
            np.sum(feature_mask, axis=1),
            scores.shape,
        )
        for label_value in (0, 1):
            joint_counts = np.sum(
                feature_mask & (label_rows == label_value),
                axis=1,
            )
            label_counts = np.broadcast_to(
                np.sum(label_rows == label_value, axis=1),
                scores.shape,
            )
            nonzero = joint_counts > 0
            ratios = np.ones_like(joint_counts, dtype=float)
            ratios[nonzero] = (
                joint_counts[nonzero] * sample_size
                / (feature_counts[nonzero] * label_counts[nonzero])
            )
            scores += np.where(
                nonzero,
                joint_counts / sample_size * np.log2(ratios),
                0.0,
            )

    return scores.reshape(batch_shape + (features.shape[1],))


def _max_mutual_information(features, labels, axis=-1):
    return np.asarray(np.max(
        _mutual_information_scores(features, labels, axis=axis),
        axis=-1,
    ))


def _permutation_pvalue(features, labels, seed, n_resamples=PERMUTATIONS):
    generator = np.random.default_rng(seed)

    def statistic(permuted_labels, axis=-1):
        return _max_mutual_information(features, permuted_labels, axis=axis)

    result = permutation_test(
        (labels,),
        statistic,
        permutation_type="pairings",
        vectorized=True,
        n_resamples=n_resamples,
        batch=128,
        rng=generator,
    )
    return float(result.pvalue)


def _case_data(seed, case_index, split, sample_size):
    generator = np.random.default_rng(np.random.SeedSequence([seed, case_index, split]))
    features = generator.integers(
        0,
        2,
        size=(sample_size, FEATURE_COUNT),
        dtype=np.int8,
    )
    probability = (
        np.full(sample_size, 0.5)
        if case_index == 0
        else np.where(features[:, 0] == 1, 0.75, 0.25)
    )
    labels = generator.binomial(1, probability).astype(np.int8)
    return features, labels


def _predict_probability(features, labels, target_features, feature_index=None):
    if feature_index is None:
        return np.full(
            len(target_features),
            (int(np.sum(labels)) + 1) / (len(labels) + 2),
        )

    probabilities = []
    for value in (0, 1):
        selected = features[:, feature_index] == value
        successes = int(np.sum(labels[selected]))
        probabilities.append((successes + 1) / (int(np.sum(selected)) + 2))
    return np.where(
        target_features[:, feature_index] == 1,
        probabilities[1],
        probabilities[0],
    )


def _brier(predictions, labels):
    return float(np.mean((predictions - labels) ** 2))


def _replicate(seed, case_index, n_resamples):
    features, labels = _case_data(seed, case_index, 0, SAMPLE_SIZE)
    holdout_features, holdout_labels = _case_data(
        seed,
        case_index,
        1,
        HOLDOUT_SIZE,
    )
    scores = _mutual_information_scores(features, labels)
    selected_feature = int(np.argmax(scores))
    max_pvalue = _permutation_pvalue(
        features,
        labels,
        np.random.SeedSequence([seed, case_index, 2]),
        n_resamples,
    )
    fixed_feature_pvalue = _permutation_pvalue(
        features[:, :1],
        labels,
        np.random.SeedSequence([seed, case_index, 3]),
        n_resamples,
    )

    baseline = _brier(
        _predict_probability(features, labels, holdout_features),
        holdout_labels,
    )
    selected = _brier(
        _predict_probability(
            features,
            labels,
            holdout_features,
            selected_feature,
        ),
        holdout_labels,
    )
    gated = selected if max_pvalue <= ALPHA else baseline

    return {
        "max_pvalue": max_pvalue,
        "fixed_feature_pvalue": fixed_feature_pvalue,
        "maximum_information_gain_bits": float(np.max(scores)),
        "selected_feature": selected_feature,
        "selected_brier_improvement": baseline - selected,
        "gated_brier_improvement": baseline - gated,
    }


def _proportion_summary(replicates, key):
    count = sum(item[key] <= ALPHA for item in replicates)
    total = len(replicates)
    interval = binomtest(count, total).proportion_ci(
        confidence_level=0.95,
        method="wilson",
    )
    return {
        "count": count,
        "replicates": total,
        "rate": count / total,
        "ci95_wilson": [float(interval.low), float(interval.high)],
    }


def _mean_summary(values):
    mean = statistics.fmean(values)
    standard_deviation = statistics.stdev(values) if len(values) > 1 else 0.0
    standard_error = standard_deviation / math.sqrt(len(values))
    return {
        "mean": mean,
        "sd": standard_deviation,
        "ci95_normal": [mean - 1.96 * standard_error, mean + 1.96 * standard_error],
    }


def _summarize_case(replicates):
    return {
        "max_statistic_rejection_rate": _proportion_summary(
            replicates,
            "max_pvalue",
        ),
        "predeclared_feature_rejection_rate": _proportion_summary(
            replicates,
            "fixed_feature_pvalue",
        ),
        "mean_maximum_information_gain_bits": _mean_summary([
            item["maximum_information_gain_bits"] for item in replicates
        ]),
        "selected_feature_brier_improvement": _mean_summary([
            item["selected_brier_improvement"] for item in replicates
        ]),
        "permutation_gated_brier_improvement": _mean_summary([
            item["gated_brier_improvement"] for item in replicates
        ]),
    }


def _pilot_thresholds(null_summary, signal_summary):
    null_rate = null_summary["max_statistic_rejection_rate"]["rate"]
    signal_power = signal_summary["max_statistic_rejection_rate"]["rate"]
    signal_differences = [
        item["gated_brier_improvement"] for item in signal_summary["replicates"]
    ]
    return {
        "null_rate_limit": min(
            1.0,
            ALPHA + 2 * math.sqrt(null_rate * (1.0 - null_rate) / PILOT_REPLICATIONS),
        ),
        "signal_power_floor": max(
            0.0,
            signal_power
            - 2 * math.sqrt(signal_power * (1.0 - signal_power) / PILOT_REPLICATIONS),
        ),
        "brier_improvement_delta": (
            2 * statistics.stdev(signal_differences) / math.sqrt(PILOT_REPLICATIONS)
        ),
    }


def _run_replicates(seed_offset, replication_count, n_resamples):
    cases = {}
    for case_index, case_name in enumerate(("null", "signal")):
        replicates = [
            _replicate(seed_offset + replicate, case_index, n_resamples)
            for replicate in range(replication_count)
        ]
        summary = _summarize_case(replicates)
        summary["replicates"] = replicates
        cases[case_name] = summary
    return cases


def run_pilot():
    cases = _run_replicates(0, PILOT_REPLICATIONS, PERMUTATIONS)
    thresholds = _pilot_thresholds(cases["null"], cases["signal"])
    for summary in cases.values():
        summary.pop("replicates")
    return {
        "phase": "pilot",
        "configuration": _configuration(PILOT_REPLICATIONS, 0),
        "cases": cases,
        "frozen_thresholds": thresholds,
        "limits": _study_limits(),
    }


def run_confirmatory(thresholds):
    if not isinstance(thresholds, dict):
        raise ValueError("confirmatory phase requires frozen pilot thresholds")
    required = (
        "null_rate_limit",
        "signal_power_floor",
        "brier_improvement_delta",
    )
    if any(key not in thresholds for key in required):
        raise ValueError("confirmatory phase requires all frozen pilot thresholds")
    for key in required:
        value = thresholds[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a finite number")
        try:
            finite = math.isfinite(value)
        except OverflowError as exc:
            raise ValueError(f"{key} must be finite") from exc
        if not finite or value < 0 or value > 1:
            raise ValueError(f"{key} must be finite and in [0, 1]")

    cases = _run_replicates(
        CONFIRMATORY_SEED_OFFSET,
        CONFIRMATORY_REPLICATIONS,
        PERMUTATIONS,
    )
    null_summary = cases["null"]
    signal_summary = cases["signal"]
    null_summary.pop("replicates")
    signal_summary.pop("replicates")

    null_upper = null_summary["max_statistic_rejection_rate"]["ci95_wilson"][1]
    signal_lower = signal_summary["max_statistic_rejection_rate"]["ci95_wilson"][0]
    brier_lower = signal_summary["permutation_gated_brier_improvement"]["ci95_normal"][0]
    gates = {
        "null_rate_within_frozen_allowance": null_upper <= thresholds["null_rate_limit"],
        "signal_power_above_frozen_floor": signal_lower >= thresholds["signal_power_floor"],
        "signal_brier_improvement_above_frozen_delta": (
            brier_lower > thresholds["brier_improvement_delta"]
        ),
    }
    return {
        "phase": "confirmatory",
        "configuration": _configuration(
            CONFIRMATORY_REPLICATIONS,
            CONFIRMATORY_SEED_OFFSET,
        ),
        "cases": cases,
        "frozen_thresholds": dict(thresholds),
        "gates": gates,
        "all_gates_pass": all(gates.values()),
        "production_change_recommended": False,
        "limits": _study_limits(),
    }


def _configuration(replicates, seed_offset):
    return {
        "training_episodes": SAMPLE_SIZE,
        "binary_features": FEATURE_COUNT,
        "holdout_episodes": HOLDOUT_SIZE,
        "permutation_resamples": PERMUTATIONS,
        "alpha": ALPHA,
        "replications": replicates,
        "seed_offset": seed_offset,
    }


def _study_limits():
    return (
        "Synthetic iid binary episodes only; results do not establish causal "
        "effects, real-history calibration, or validity under dependence or shift."
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "confirmatory"))
    parser.add_argument("--null-rate-limit", type=float)
    parser.add_argument("--signal-power-floor", type=float)
    parser.add_argument("--brier-improvement-delta", type=float)
    args = parser.parse_args(argv)
    if args.phase == "pilot":
        if any(value is not None for value in (
            args.null_rate_limit,
            args.signal_power_floor,
            args.brier_improvement_delta,
        )):
            parser.error("pilot phase does not accept frozen thresholds")
        result = run_pilot()
    else:
        result = run_confirmatory({
            "null_rate_limit": args.null_rate_limit,
            "signal_power_floor": args.signal_power_floor,
            "brier_improvement_delta": args.brier_improvement_delta,
        })
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
