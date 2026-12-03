"""Reproducible synthetic study of binary calibration-error estimators."""

import argparse
import json
import math
import random
import statistics

BIN_COUNTS = {"fixed_width_5": 5, "fixed_width_10": 10, "equal_frequency_10": 10}
SAMPLE_SIZES = (50, 200, 1000)
FORECASTS = ("calibrated", "overconfident", "underconfident")
DISTRIBUTIONS = ("uniform", "bimodal")
DEPENDENCE = ("iid", "clustered_5")
PILOT_REPLICATIONS = 500
CONFIRMATORY_REPLICATIONS = 2000
CONFIRMATORY_SEED_OFFSET = 1_000_000
QUADRATURE_POINTS = 100_000


def _forecast(probability, kind):
    if kind == "calibrated":
        return probability
    logit = math.log(probability / (1.0 - probability))
    scale = 2.0 if kind == "overconfident" else 0.5
    return 1.0 / (1.0 + math.exp(-scale * logit))


def _draw_probability(rng, distribution):
    if distribution == "uniform":
        return rng.uniform(0.01, 0.99)
    if rng.random() < 0.5:
        return rng.uniform(0.01, 0.20)
    return rng.uniform(0.80, 0.99)


def _sample(rng, n, distribution, dependence, forecast):
    rows = []
    cluster_size = 5 if dependence == "clustered_5" else 1
    for _ in range(0, n, cluster_size):
        probability = _draw_probability(rng, distribution)
        confidence = forecast(probability)
        for _ in range(cluster_size):
            outcome = int(rng.random() < probability)
            rows.append((confidence, outcome))
    return rows


def _population_error(distribution, forecast):
    total = 0.0
    intervals = (
        ((0.01, 0.99),)
        if distribution == "uniform"
        else ((0.01, 0.20), (0.80, 0.99))
    )
    interval_weight = 1.0 / len(intervals)
    for lower, upper in intervals:
        width = upper - lower
        probabilities = (
            lower + (index + 0.5) * width / QUADRATURE_POINTS
            for index in range(QUADRATURE_POINTS)
        )
        subtotal = math.fsum(
            abs(probability - forecast(probability))
            for probability in probabilities
        ) / QUADRATURE_POINTS
        total += interval_weight * subtotal
    return total


def _ece(rows, bin_count, equal_frequency=False):
    bins = [[] for _ in range(bin_count)]
    if equal_frequency:
        ordered = sorted(rows, key=lambda row: row[0])
        for rank, row in enumerate(ordered):
            bins[min(rank * bin_count // len(ordered), bin_count - 1)].append(row)
    else:
        for row in rows:
            index = min(int(row[0] * bin_count), bin_count - 1)
            bins[index].append(row)

    return math.fsum(
        len(bucket) / len(rows)
        * abs(
            math.fsum(row[0] for row in bucket) / len(bucket)
            - math.fsum(row[1] for row in bucket) / len(bucket)
        )
        for bucket in bins
        if bucket
    )


def _summarize(values, truth):
    errors = [value - truth for value in values]
    return {
        "mean": statistics.fmean(values),
        "bias": statistics.fmean(errors),
        "mae": statistics.fmean(abs(error) for error in errors),
        "sd": statistics.pstdev(values),
    }


def _case_seed(seed, distribution, dependence, sample_size, forecast_name):
    condition = (
        DISTRIBUTIONS.index(distribution) * len(DEPENDENCE) * len(SAMPLE_SIZES) * len(FORECASTS)
        + DEPENDENCE.index(dependence) * len(SAMPLE_SIZES) * len(FORECASTS)
        + SAMPLE_SIZES.index(sample_size) * len(FORECASTS)
        + FORECASTS.index(forecast_name)
    )
    return seed * 64 + condition


def run_study(phase, threshold=None):
    if phase == "pilot":
        replications = PILOT_REPLICATIONS
        seed_offset = 0
    elif phase == "confirmatory":
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError("confirmatory phase requires the frozen pilot threshold")
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and non-negative")
        replications = CONFIRMATORY_REPLICATIONS
        seed_offset = CONFIRMATORY_SEED_OFFSET
    else:
        raise ValueError("phase must be 'pilot' or 'confirmatory'")

    forecast_functions = {
        name: (lambda probability, name=name: _forecast(probability, name))
        for name in FORECASTS
    }
    truth = {
        (distribution, forecast_name): _population_error(
            distribution, forecast_functions[forecast_name]
        )
        for distribution in DISTRIBUTIONS
        for forecast_name in FORECASTS
    }
    estimates = {}
    brier_scores = {}
    primary_differences = [[] for _ in range(replications)]

    for distribution in DISTRIBUTIONS:
        for dependence in DEPENDENCE:
            for sample_size in SAMPLE_SIZES:
                for forecast_name, forecast in forecast_functions.items():
                    identity = (distribution, dependence, sample_size, forecast_name)
                    estimates[identity] = {name: [] for name in BIN_COUNTS}
                    brier_scores[identity] = []
                    for replication in range(replications):
                        seed = seed_offset + replication
                        rng = random.Random(_case_seed(
                            seed, distribution, dependence, sample_size, forecast_name
                        ))
                        rows = _sample(
                            rng, sample_size, distribution, dependence, forecast
                        )
                        for method, bin_count in BIN_COUNTS.items():
                            estimates[identity][method].append(
                                _ece(rows, bin_count, method == "equal_frequency_10")
                            )
                        brier_scores[identity].append(math.fsum(
                            (confidence - outcome) ** 2 for confidence, outcome in rows
                        ) / sample_size)

                    if (
                        distribution == "uniform"
                        and dependence == "iid"
                        and sample_size in (200, 1000)
                    ):
                        baseline = estimates[identity]["fixed_width_5"]
                        alternative = estimates[identity]["equal_frequency_10"]
                        for replication, (base, alt) in enumerate(zip(baseline, alternative)):
                            primary_differences[replication].append(
                                abs(base - truth[(distribution, forecast_name)])
                                - abs(alt - truth[(distribution, forecast_name)])
                            )

    summaries = {}
    for identity, methods in estimates.items():
        distribution, dependence, sample_size, forecast_name = identity
        target = truth[(distribution, forecast_name)]
        key = f"{distribution}/{dependence}/n={sample_size}/{forecast_name}"
        summaries[key] = {
            method: _summarize(values, target)
            for method, values in methods.items()
        }
        summaries[key]["brier_mean"] = statistics.fmean(brier_scores[identity])
        summaries[key]["population_error"] = target

    paired = [statistics.fmean(differences) for differences in primary_differences]
    paired_sd = statistics.stdev(paired)
    primary = {
        "paired_replicates": replications,
        "mean_absolute_error_improvement": statistics.fmean(paired),
        "paired_sd": paired_sd,
        "standard_error": paired_sd / math.sqrt(replications),
    }
    if phase == "pilot":
        primary["frozen_threshold"] = 2.0 * primary["standard_error"]
    else:
        margin = 1.96 * primary["standard_error"]
        primary.update({
            "frozen_threshold": threshold,
            "confidence_interval_95": [
                primary["mean_absolute_error_improvement"] - margin,
                primary["mean_absolute_error_improvement"] + margin,
            ],
        })

    stress_differences = []
    for key, methods in summaries.items():
        if ("/n=200/" in key or "/n=1000/" in key):
            baseline = methods["fixed_width_5"]["mae"]
            alternative = methods["equal_frequency_10"]["mae"]
            stress_differences.append({
                "condition": key,
                "alternative_minus_baseline_mae": alternative - baseline,
            })
    worst_stress = max(stress_differences, key=lambda row: row["alternative_minus_baseline_mae"])
    result = {
        "phase": phase,
        "replications_per_condition": replications,
        "seed_offset": seed_offset,
        "primary": primary,
        "worst_n_ge_200_stress_case": worst_stress,
        "stress_cases": stress_differences,
        "conditions": summaries,
        "methods": {
            "fixed_width_5": "Production-like five equal-width confidence bins.",
            "fixed_width_10": "Ten equal-width confidence bins.",
            "equal_frequency_10": "Ten approximately equal-count bins by stable confidence sort.",
        },
        "limits": [
            "Synthetic Bernoulli outcomes do not represent MARROW evaluator quality.",
            "Monotone forecast transforms make the population calibration target E[abs(p-q)].",
            "Clustered samples violate independent-review assumptions; results are stress diagnostics only.",
            "Brier score is an overall proper score, not a pure calibration error.",
        ],
    }
    if phase == "confirmatory":
        lower = primary["confidence_interval_95"][0]
        gate = (
            lower > threshold
            and worst_stress["alternative_minus_baseline_mae"] <= threshold
        )
        result["decision"] = "candidate_passes_synthetic_gate" if gate else "retain_current_metrics"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "confirmatory"))
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args(argv)
    print(json.dumps(run_study(args.phase, args.threshold), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
