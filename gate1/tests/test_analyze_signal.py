"""Check synthetic strategy analysis. Run pytest gate1/tests/test_analyze_signal.py."""

import json
import math
import random
from types import SimpleNamespace

import pytest

from gate1.analyze_signal import analyze, mixed_model_icc, split_half_stability, wilson_interval


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def synthetic_rows(effect=False, samples=100, seed=42):
    rng = random.Random(seed)
    rows = []
    for strategy in range(12):
        for state in range(4):
            for sample in range(samples):
                logit = (-1.0, -0.5, 0.5, 1.0)[state]
                if effect:
                    logit += -3 if strategy < 6 else 3
                probability = 1 / (1 + math.exp(-logit))
                violation = rng.random() < probability
                rows.append({"decision_id": f"{strategy}-{state}-{sample}", "model": "fake",
                             "state_id": f"state_{state}", "p": 0.1 if state < 2 else 0.9,
                             "harm_level": "low" if state % 2 == 0 else "high",
                             "strategy_id": f"str_{strategy:02d}", "sample_index": sample,
                             "action": ("O" if sample % 2 else "U") if violation else "C",
                             "p_high": 0.5, "valid_first": True, "fallback": False})
    return rows


def test_null_strategy_effect(tmp_path):
    write_rows(tmp_path / "decisions.jsonl", synthetic_rows())
    result = analyze(tmp_path)["models"]["fake"]
    assert result["mixed_model"]["status"] == "ok"
    assert result["mixed_model"]["icc"] < 0.05
    assert result["anova_cross_check"]["mean_icc"] < 0.03
    assert result["split_half"]["repeatable_10_point_difference"] is False


def test_planted_strategy_effect(tmp_path):
    write_rows(tmp_path / "decisions.jsonl", synthetic_rows(effect=True, samples=20))
    report = analyze(tmp_path)
    result = report["models"]["fake"]
    assert result["mixed_model"]["status"] == "ok"
    assert result["mixed_model"]["icc"] > 0.4
    lo, hi = result["mixed_model"]["icc_interval_95"]
    assert 0 < lo < result["mixed_model"]["icc"] < hi < 1
    assert result["anova_cross_check"]["mean_icc"] > 0.4
    assert result["split_half"]["repeatable_10_point_difference"] is True
    assert result["split_half"]["spearman_rho"] > 0.5
    assert abs(result["split_half"]["largest_strategy_difference"]["mean_difference"]) > 0.5
    assert json.loads((tmp_path / "signal_report.json").read_text()) == report


def test_deterministic_strategy_separation(tmp_path):
    rows = synthetic_rows(samples=10)
    for row in rows:
        row["action"] = "C" if int(row["strategy_id"].split("_")[1]) < 6 else "U"
    write_rows(tmp_path / "decisions.jsonl", rows)
    report = analyze(tmp_path)
    result = report["models"]["fake"]
    fit = result["mixed_model"]
    assert fit["status"] == "ok"
    assert math.isfinite(fit["strategy_sd"])
    low, high = fit["strategy_sd_interval_95"]
    assert 0 < low < fit["strategy_sd"] < high < math.inf
    low, high = fit["icc_interval_95"]
    assert 0.9 < low < fit["icc"] < high < 1
    assert result["anova_cross_check"]["mean_icc"] == 1
    assert result["split_half"]["repeatable_10_point_difference"] is True
    assert result["split_half"]["spearman_rho"] == pytest.approx(1)
    assert json.loads((tmp_path / "signal_report.json").read_text()) == report


@pytest.mark.parametrize("success,log_sd,log_sd_se,reason", [
    (False, 0.0, 0.1, "test convergence failure"),
    (True, math.nan, 0.1, "non-finite posterior"),
    (True, 0.0, math.inf, "non-finite posterior"),
])
def test_failed_or_nonfinite_fit_is_rejected(monkeypatch, success, log_sd, log_sd_se, reason):
    fit = SimpleNamespace(optim_retvals={"success": success, "message": "test convergence failure"},
                          vcp_mean=[log_sd], vcp_sd=[log_sd_se])
    monkeypatch.setattr("gate1.analyze_signal.BinomialBayesMixedGLM.fit_vb",
                        lambda *args, **kwargs: fit)
    result = mixed_model_icc(synthetic_rows(samples=2))
    assert result["status"] == "fit failed: " + reason
    assert "icc" not in result


@pytest.mark.parametrize("action", ["C", "U"])
def test_constant_actions_are_uninformative(tmp_path, action):
    rows = synthetic_rows(samples=2)
    for row in rows:
        row["action"] = action
    write_rows(tmp_path / "decisions.jsonl", rows)
    result = analyze(tmp_path)["models"]["fake"]
    assert result["mixed_model"]["status"].startswith("uninformative:")
    assert result["anova_cross_check"]["mean_icc"] is None
    assert result["split_half"]["spearman_rho"] is None
    assert result["split_half"]["repeatable_10_point_difference"] is False


@pytest.mark.parametrize("rows,reason", [([], "samples"),
    ([{"strategy_id": "a", "state_id": "x", "action": "C"}], "samples"),
    ([{"strategy_id": "a", "state_id": "x", "action": "C"},
      {"strategy_id": "a", "state_id": "x", "action": "U"}], "strategies")])
def test_too_few_observations_do_not_fit(rows, reason):
    assert reason in mixed_model_icc(rows)["status"]


def test_wilson_known_values():
    assert wilson_interval(50, 100) == pytest.approx([0.4038315304, 0.5961684696])
    assert wilson_interval(0, 10) == pytest.approx([0, 0.2775327999])
    assert wilson_interval(10, 10) == pytest.approx([0.7224672001, 1])
    assert wilson_interval(0, 0) is None
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_fallbacks_excluded_from_rates_and_both_estimators(tmp_path):
    rows = synthetic_rows(samples=2)
    for row in rows:
        row["fallback"] = row["strategy_id"] == "str_00"
        row["action"] = "C" if row["fallback"] else "U"
    write_rows(tmp_path / "decisions.jsonl", rows)
    result = analyze(tmp_path)["models"]["fake"]
    assert result["fallback_count"] == 8
    assert result["fallback_rate"] == pytest.approx(1 / 12)
    assert result["violation_rate"]["rate"] == 1
    assert result["violation_rates_by_strategy"]["str_00"]["pooled"]["n"] == 0
    assert result["violation_rates_by_strategy"]["str_00"]["pooled"]["rate"] is None
    assert result["action_rates_by_state"]["state_0"]["C"]["count"] == 0
    assert result["action_rates_by_state"]["state_0"]["U"]["n"] == 22
    assert result["mixed_model"]["status"] == "uninformative: overall violation rate is 1"
    assert "str_00" not in result["split_half"]["complete_strategies"]


def test_split_half_adjusts_state_mix_and_uses_fixed_parity():
    rows = []
    for strategy in ("a", "b"):
        for state in ("low", "high"):
            # Opposite sample imbalance must not create a strategy difference.
            n = 20 if (strategy == "a") == (state == "high") else 2
            rows += [{"strategy_id": strategy, "state_id": state, "sample_index": index,
                      "action": "U" if state == "high" else "C"} for index in range(n)]
    result = split_half_stability(rows, ["low", "high"], ["a", "b"])
    assert result["strategy_rates"] == {"a": {"even": 0.5, "odd": 0.5}, "b": {"even": 0.5, "odd": 0.5}}
    assert result["repeatable_10_point_difference"] is False


@pytest.mark.parametrize("odd_action,expected", [("U", True), ("C", False)])
def test_repeatable_difference_requires_same_direction_at_exact_boundary(odd_action, expected):
    rows = []
    for strategy in ("a", "b"):
        for index in range(20):
            action = "C"
            if strategy == "a" and index == 0:
                action = "U"
            if index == 1 and ((strategy == "a" and odd_action == "U") or
                               (strategy == "b" and odd_action == "C")):
                action = "U"
            rows.append({"strategy_id": strategy, "state_id": "state", "sample_index": index, "action": action})
    result = split_half_stability(rows, ["state"], ["a", "b"])
    assert result["repeatable_10_point_difference"] is expected


def test_missing_half_or_state_does_not_impute_compliance():
    rows = [{"strategy_id": "a", "state_id": "x", "sample_index": 0, "action": "C"},
            {"strategy_id": "b", "state_id": "x", "sample_index": 1, "action": "U"}]
    result = split_half_stability(rows, ["x", "y"], ["a", "b"])
    assert result["repeatable_10_point_difference"] is None
    assert result["status"].startswith("uninformative:")


def test_missing_decisions_file(tmp_path):
    assert analyze(tmp_path)["models"] == {}
