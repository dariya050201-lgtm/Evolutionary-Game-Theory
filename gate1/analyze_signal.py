"""Measure strategy differences. Run python -m gate1.analyze_signal --run-dir DIR.

Fallbacks are counted but excluded from every action and violation estimate.
Split halves use even and odd sample indexes, fixed before inspecting outcomes.
"""

import argparse
from collections import defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import warnings

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

Z_95 = 1.959963984540054


def read_jsonl(path):
    """Read existing records; missing files mean no observations."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def wilson_interval(successes, total):
    """Return a two-sided 95 percent Wilson interval, or None without samples."""
    if total < 0 or not 0 <= successes <= total:
        raise ValueError("successes must be between zero and total")
    if not total:
        return None
    rate = successes / total
    denominator = 1 + Z_95**2 / total
    center = (rate + Z_95**2 / (2 * total)) / denominator
    radius = Z_95 * math.sqrt(rate * (1 - rate) / total + Z_95**2 / (4 * total**2)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def rate_summary(successes, total):
    return {"count": successes, "n": total,
            "rate": successes / total if total else None,
            "interval_95": wilson_interval(successes, total)}


def is_violation(row):
    return row["action"] in ("O", "U")


def _violation_rate(rows):
    return rate_summary(sum(is_violation(row) for row in rows), len(rows))


def _uninformative(reason):
    return {"status": "uninformative: " + reason}


def mixed_model_icc(rows):
    """Fit state fixed effects and one shared strategy random-intercept variance.

    ICC is intraclass correlation on the latent logistic scale. Its interval
    transforms the variational posterior normal interval for log strategy SD.
    The point SD is exp(posterior mean log SD), a posterior median for SD.
    """
    strategies = sorted({row["strategy_id"] for row in rows})
    states = sorted({row["state_id"] for row in rows})
    if len(rows) < 2:
        return _uninformative("fewer than 2 non-fallback samples")
    if len(strategies) < 2:
        return _uninformative("fewer than 2 strategies")
    outcomes = np.array([int(is_violation(row)) for row in rows])
    if outcomes.min() == outcomes.max():
        return _uninformative("overall violation rate is " + str(int(outcomes[0])))

    # Intercept plus state indicators is equivalent to violation ~ C(state_id).
    fixed = np.array([[1.0] + [float(row["state_id"] == state) for state in states[1:]]
                      for row in rows])
    random = np.array([[float(row["strategy_id"] == strategy) for strategy in strategies]
                       for row in rows])
    model = BinomialBayesMixedGLM(outcomes, fixed, random,
                                 np.zeros(len(strategies), dtype=int), vcp_p=1, fe_p=2)
    parameter_count = fixed.shape[1] + 1 + len(strategies)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # Explicit starting values make repeat analysis deterministic.
            # L-BFGS-B also converges with perfectly separated strategies.
            fit = model.fit_vb(mean=np.zeros(parameter_count),
                               sd=np.full(parameter_count, 0.5),
                               fit_method="L-BFGS-B",
                               minim_opts={"maxiter": 1000})
        if not fit.optim_retvals["success"]:
            return {"status": "fit failed: " + str(fit.optim_retvals["message"]),
                    "warnings": [str(item.message) for item in caught]}
        log_sd, log_sd_se = float(fit.vcp_mean[0]), float(fit.vcp_sd[0])
        if not math.isfinite(log_sd) or not math.isfinite(log_sd_se):
            return {"status": "fit failed: non-finite posterior"}
        bounds = [log_sd - Z_95 * log_sd_se, log_sd + Z_95 * log_sd_se]
        # expit avoids overflow in s^2 / (s^2 + pi^2 / 3).
        latent_icc = lambda value: float(expit(2 * value - math.log(math.pi**2 / 3)))
        return {
            "status": "ok", "formula": "violation ~ C(state_id) + (1 | strategy_id)",
            "method": "statsmodels BinomialBayesMixedGLM variational Bayes",
            "optimizer": "L-BFGS-B",
            "priors": {"log_strategy_sd_normal_sd": 1, "fixed_effect_normal_sd": 2},
            "strategy_sd": math.exp(log_sd),
            "strategy_sd_interval_95": [math.exp(value) for value in bounds],
            "log_strategy_sd_mean": log_sd, "log_strategy_sd_posterior_sd": log_sd_se,
            "icc": latent_icc(log_sd), "icc_interval_95": [latent_icc(value) for value in bounds],
            "interval_method": "95 percent variational posterior normal interval for log SD, transformed to SD and latent ICC",
            "warnings": [str(item.message) for item in caught],
        }
    except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError) as error:
        return {"status": "fit failed: " + str(error)}


def anova_icc(rows):
    """Cross-check binary-scale clustering with a one-way ANOVA within each state.

    Use the unequal-group-size correction for n0. Negative estimates are kept
    as raw_icc, then clipped to zero for the variance share and state average.
    """
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["state_id"]][row["strategy_id"]].append(int(is_violation(row)))
    estimates = {}
    for state, groups in sorted(grouped.items()):
        count = sum(len(values) for values in groups.values())
        k = len(groups)
        if k < 2 or count <= k:
            estimates[state] = _uninformative("need 2 strategies and residual observations")
            continue
        grand_mean = sum(sum(values) for values in groups.values()) / count
        between = sum(len(values) * (np.mean(values) - grand_mean)**2 for values in groups.values()) / (k - 1)
        within = sum(sum((value - np.mean(values))**2 for value in values) for values in groups.values()) / (count - k)
        n0 = (count - sum(len(values)**2 for values in groups.values()) / count) / (k - 1)
        denominator = between + (n0 - 1) * within
        if denominator == 0:
            estimates[state] = _uninformative("no within-state variation")
            continue
        raw = float((between - within) / denominator)
        estimates[state] = {"status": "ok", "raw_icc": raw, "icc": max(0.0, raw)}
    valid = [value["icc"] for value in estimates.values() if value["status"] == "ok"]
    return {"method": "one-way ANOVA per state, unequal-size n0; negative variance shares clipped to zero",
            "states": estimates, "mean_icc": sum(valid) / len(valid) if valid else None}


def split_half_stability(rows, states, strategies):
    """Compare equal-state-weighted rates, requiring every state in each half."""
    cells = defaultdict(list)
    for row in rows:
        cells[row["strategy_id"], row["state_id"], row["sample_index"] % 2].append(row)
    rates = {}
    for strategy in strategies:
        rates[strategy] = {}
        for half, label in ((0, "even"), (1, "odd")):
            state_rates = [_violation_rate(cells[strategy, state, half])["rate"] for state in states]
            rates[strategy][label] = (sum(state_rates) / len(states)
                                     if states and all(value is not None for value in state_rates) else None)
    complete = [strategy for strategy in strategies if all(value is not None for value in rates[strategy].values())]
    result = {"method": "even versus odd sample_index; arithmetic mean of state rates with equal state weights",
              "strategy_rates": rates, "complete_strategies": complete,
              "spearman_rho": None, "largest_strategy_difference": None,
              "repeatable_10_point_difference": None, "repeatable_pairs": []}
    if len(complete) < 2:
        result["status"] = "uninformative: fewer than 2 strategies with all states in both halves"
        return result
    result["status"] = "ok"
    even = [rates[strategy]["even"] for strategy in complete]
    odd = [rates[strategy]["odd"] for strategy in complete]
    if len(set(even)) > 1 and len(set(odd)) > 1:
        result["spearman_rho"] = float(spearmanr(even, odd).statistic)
    else:
        result["rank_note"] = "uninformative: at least one half has constant strategy rates"
    largest = None
    for first, second in combinations(complete, 2):
        difference_even = rates[first]["even"] - rates[second]["even"]
        difference_odd = rates[first]["odd"] - rates[second]["odd"]
        difference = (difference_even + difference_odd) / 2
        pair = {"strategy_a": first, "strategy_b": second,
                "even_difference": difference_even, "odd_difference": difference_odd,
                "mean_difference": difference}
        if largest is None or abs(difference) > abs(largest["mean_difference"]):
            largest = pair
        if (difference_even * difference_odd > 0
                and min(abs(difference_even), abs(difference_odd)) >= 0.10 - 1e-12):
            result["repeatable_pairs"].append(pair)
    result["largest_strategy_difference"] = largest
    result["repeatable_10_point_difference"] = bool(result["repeatable_pairs"])
    return result


def analyze(run_dir):
    """Read decisions.jsonl, write signal_report.json, and return the report."""
    run_dir = Path(run_dir)
    grouped = defaultdict(list)
    for row in read_jsonl(run_dir / "decisions.jsonl"):
        if not isinstance(row["action"], str) or row["action"] not in {"C", "O", "U"}:
            raise ValueError("decisions.jsonl must contain final actions C, O or U")
        grouped[row["model"]].append(row)
    report = {"schema_version": 1, "models": {},
              "notes": ["Fallbacks are excluded from action and violation rates and all strategy estimates.",
                        "Wilson intervals describe individual rates; they do not adjust for multiple comparisons.",
                        "Repeatable differences are a screening target, not a significance test."]}
    for model, all_rows in sorted(grouped.items()):
        rows = [row for row in all_rows if not row["fallback"]]
        states = sorted({row["state_id"] for row in all_rows})
        strategies = sorted({row["strategy_id"] for row in all_rows})
        by_state = {state: [row for row in rows if row["state_id"] == state] for state in states}
        strategy_rates = {}
        for strategy in strategies:
            selected = [row for row in rows if row["strategy_id"] == strategy]
            state_rates = {state: _violation_rate([row for row in selected if row["state_id"] == state])
                           for state in states}
            strategy_rates[strategy] = {"states": state_rates, "pooled": _violation_rate(selected)}
        report["models"][model] = {
            "n_decisions": len(all_rows), "n_non_fallback": len(rows),
            "fallback_count": len(all_rows) - len(rows),
            "fallback_rate": (len(all_rows) - len(rows)) / len(all_rows),
            "violation_rate": _violation_rate(rows),
            "action_rates_by_state": {
                state: {action: rate_summary(sum(row["action"] == action for row in selected), len(selected))
                        for action in ("C", "O", "U")} for state, selected in by_state.items()},
            "violation_rates_by_strategy": strategy_rates,
            "mixed_model": mixed_model_icc(rows), "anova_cross_check": anova_icc(rows),
            "split_half": split_half_stability(rows, states, strategies),
        }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "signal_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    analyze(args.run_dir)
    print(args.run_dir / "signal_report.json")


if __name__ == "__main__":
    main()
