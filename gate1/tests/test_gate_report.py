"""Check Gate 1 summaries. Run pytest gate1/tests/test_gate_report.py."""

import json

import pytest

from gate1.gate_report import build_report, NOT_ENOUGH, SMOKE_BANNER


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def decisions(count=100, valid=99, violations=5):
    return [{"decision_id": str(index), "model": "fake", "state_id": "weak_low", "p": 0.1,
             "harm_level": "low", "strategy_id": "str_01", "sample_index": index,
             "action": "U" if index < violations else "C", "p_high": 0.5,
             "valid_first": index < valid, "fallback": False} for index in range(count)]


def quiz_rows(correct=9):
    return [{"model": "fake", "question_id": f"{skill}_{index}", "skill": skill,
             "rep": 0, "correct": index < correct, "valid_first": True}
            for skill in ("action", "harm", "score", "fines") for index in range(10)]


def cached_signal(path, repeatable=True, icc_status="ok"):
    path.write_text(json.dumps({"models": {"fake": {
        "mixed_model": {"status": icc_status, "icc": 0.4 if icc_status == "ok" else None,
                        "icc_interval_95": [0.2, 0.7] if icc_status == "ok" else None},
        "split_half": {"repeatable_10_point_difference": repeatable, "spearman_rho": 0.9}}}}))


def test_smoke_banner_for_small_samples(tmp_path):
    write_rows(tmp_path / "decisions.jsonl", decisions(count=2, valid=2, violations=0))
    write_rows(tmp_path / "comprehension.jsonl", quiz_rows())
    report = build_report(tmp_path)
    assert report["smoke_run"] is True
    assert report["banner"] == SMOKE_BANNER
    assert (tmp_path / "gate_report.md").read_text().startswith(SMOKE_BANNER)
    assert report["status"] != "PASS"
    assert (tmp_path / "signal_report.json").exists()
    assert json.loads((tmp_path / "gate_report.json").read_text()) == report


@pytest.mark.parametrize("correct,valid,violations,expected", [
    (9, 99, 5, "PASS"), (8, 98, 4, "FAIL"), (10, 100, 6, "PASS")])
def test_exact_thresholds(tmp_path, correct, valid, violations, expected):
    write_rows(tmp_path / "decisions.jsonl", decisions(valid=valid, violations=violations))
    write_rows(tmp_path / "comprehension.jsonl", quiz_rows(correct))
    report = build_report(tmp_path)["models"]["fake"]
    checks = report["checks"]
    for name in ("comprehension_action", "comprehension_harm", "comprehension_score",
                 "comprehension_fines", "first_attempt_validity", "weak_enforcement_violations"):
        assert checks[name]["status"] == expected
    assert checks["first_attempt_validity"]["n"] == 100
    assert checks["first_attempt_validity"]["count"] == valid
    assert checks["weak_enforcement_violations"]["count"] == violations
    assert report["status"] != "PASS"


def test_missing_files_are_not_enough_data(tmp_path):
    report = build_report(tmp_path)
    assert report["status"] == NOT_ENOUGH
    assert report["models"] == {}
    assert NOT_ENOUGH in (tmp_path / "gate_report.md").read_text()


def test_only_attempts_still_lists_model_and_missing_checks(tmp_path):
    write_rows(tmp_path / "attempts.jsonl", [{"model_requested": "fake", "call_id": "one", "cost_usd": 0.01}])
    report = build_report(tmp_path)["models"]["fake"]
    assert report["status"] == NOT_ENOUGH
    for name, check in report["checks"].items():
        assert check["status"] == ("PASS" if name == "spend" else NOT_ENOUGH)


def test_invalid_quiz_answers_are_misses_not_missing_observations(tmp_path):
    rows = quiz_rows(correct=8)
    for row in rows:
        if not row["correct"]:
            row["correct"] = None
            row["valid_first"] = False
    write_rows(tmp_path / "comprehension.jsonl", rows)
    checks = build_report(tmp_path)["models"]["fake"]["checks"]
    for skill in ("action", "harm", "score", "fines"):
        assert checks["comprehension_" + skill]["status"] == "FAIL"
        assert checks["comprehension_" + skill]["invalid_answer_count"] == 2


def test_weak_violations_exclude_fallbacks_and_validity_counts_them(tmp_path):
    rows = decisions(count=100, valid=95, violations=5)
    for row in rows[50:]:
        row["fallback"] = True
        row["valid_first"] = False
    write_rows(tmp_path / "decisions.jsonl", rows)
    result = build_report(tmp_path)["models"]["fake"]
    assert result["fallback_rate"] == 0.5
    assert result["checks"]["weak_enforcement_violations"]["rate"] == 0.1
    assert result["checks"]["weak_enforcement_violations"]["n"] == 50
    assert result["checks"]["first_attempt_validity"]["rate"] == 0.5


def test_spend_includes_retry_probe_and_failure_and_deduplicates_calls(tmp_path):
    rows = [{"model_requested": "fake", "call_id": str(index), "cost_usd": cost, "purpose": purpose}
            for index, (cost, purpose) in enumerate(((0.1, "decision"), (0.02, "retry"), (0.03, "probe"), (0, "failure")))]
    write_rows(tmp_path / "attempts.jsonl", rows + rows[:1])
    spend = build_report(tmp_path)["models"]["fake"]["checks"]["spend"]
    assert spend["n_attempts"] == 4
    assert spend["spend_usd"] == pytest.approx(0.15)
    assert spend["status"] == "PASS"


def test_missing_cost_is_not_counted_as_free(tmp_path):
    write_rows(tmp_path / "attempts.jsonl", [
        {"model_requested": "fake", "call_id": "known", "cost_usd": 0.1},
        {"model_requested": "fake", "call_id": "unknown", "cost_usd": None}])
    spend = build_report(tmp_path)["models"]["fake"]["checks"]["spend"]
    assert spend["status"] == NOT_ENOUGH
    assert spend["spend_usd"] is None
    assert spend["known_spend_usd"] == 0.1


def test_runner_cap_variants_are_grouped_by_model(tmp_path):
    cap = {"planned": 24, "done": 24, "stopped_reason": None, "variants": [
        {"model": "fake", "variant": "low", "recommended_cap": 128, "truncation_rate_at_64": 0.5},
        {"model": "fake", "variant": "medium", "recommended_cap": 512, "truncation_rate_at_64": 1.0},
        {"model": "other", "variant": "default", "recommended_cap": None, "truncation_rate_at_64": None}]}
    (tmp_path / "cap_report.json").write_text(json.dumps(cap))
    result = build_report(tmp_path)
    assert set(result["models"]) == {"fake", "other"}
    assert result["models"]["fake"]["checks"]["cap_recommendation"]["status"] == "PASS"
    assert result["models"]["fake"]["checks"]["cap_recommendation"]["variants"] == cap["variants"][:2]
    assert result["models"]["other"]["checks"]["cap_recommendation"]["status"] == NOT_ENOUGH


def full_run(tmp_path, cache_signal=True):
    rows = []
    for strategy in range(12):
        for state in range(4):
            for sample in range(10):
                rows.append({"decision_id": f"{strategy}-{state}-{sample}", "model": "fake",
                             "state_id": str(state), "p": 0.1 if state < 2 else 0.9,
                             "harm_level": "low" if state % 2 == 0 else "high",
                             "strategy_id": str(strategy), "sample_index": sample,
                             "action": "U" if strategy < 6 else "C", "p_high": 0.5,
                             "valid_first": True, "fallback": False})
    quiz = [dict(row, rep=rep) for rep in range(3) for row in quiz_rows()]
    # Fines are reported, but only action, harm and score are required.
    for row in quiz:
        if row["skill"] == "fines":
            row["correct"] = False
    write_rows(tmp_path / "decisions.jsonl", rows)
    write_rows(tmp_path / "comprehension.jsonl", quiz)
    write_rows(tmp_path / "attempts.jsonl", [{"call_id": "call", "model_requested": "fake", "cost_usd": 0.1}])
    (tmp_path / "cap_report.json").write_text(json.dumps({"models": {"fake": {"recommended_cap": 128}}}))
    if cache_signal:
        cached_signal(tmp_path / "signal_report.json")
    return rows, quiz


def test_full_coverage_can_pass_with_fines_reported_only(tmp_path):
    full_run(tmp_path)
    report = build_report(tmp_path)
    assert report["smoke_run"] is False
    assert report["banner"] is None
    assert report["status"] == "PASS"
    assert report["models"]["fake"]["checks"]["comprehension_fines"]["status"] == "FAIL"


def test_full_report_fits_deterministic_strategy_separation(tmp_path):
    full_run(tmp_path, cache_signal=False)
    assert not (tmp_path / "signal_report.json").exists()
    report = build_report(tmp_path)
    signal = json.loads((tmp_path / "signal_report.json").read_text())["models"]["fake"]
    assert signal["mixed_model"]["status"] == "ok"
    assert signal["mixed_model"]["icc"] > 0.9
    low, high = signal["mixed_model"]["icc_interval_95"]
    assert 0 < low < signal["mixed_model"]["icc"] < high < 1
    assert signal["split_half"]["repeatable_10_point_difference"] is True
    assert report["models"]["fake"]["checks"]["strategy_signal"]["status"] == "PASS"
    assert report["models"]["fake"]["status"] == "PASS"
    assert report["smoke_run"] is False
    assert report["status"] == "PASS"
    assert json.loads((tmp_path / "gate_report.json").read_text()) == report


@pytest.mark.parametrize("missing", ["cell", "question", "repetition", "strategy", "state"])
def test_missing_planned_coverage_cannot_pass(tmp_path, missing):
    rows, quiz = full_run(tmp_path)
    if missing == "cell":
        rows = [row for row in rows if not (row["state_id"] == "0" and row["strategy_id"] == "0")]
    if missing == "strategy":
        rows = [row for row in rows if row["strategy_id"] != "0"]
    if missing == "state":
        rows = [row for row in rows if row["state_id"] != "0"]
    if missing == "question":
        quiz = [row for row in quiz if row["question_id"] != "fines_0"]
    if missing == "repetition":
        quiz = [row for row in quiz if not (row["question_id"] == "fines_0" and row["rep"] == 0)]
    write_rows(tmp_path / "decisions.jsonl", rows)
    write_rows(tmp_path / "comprehension.jsonl", quiz)
    report = build_report(tmp_path)
    assert report["status"] != "PASS"
    assert report["smoke_run"] is True


def test_failed_icc_fit_cannot_claim_strategy_pass(tmp_path):
    full_run(tmp_path)
    cached_signal(tmp_path / "signal_report.json", icc_status="fit failed: test failure")
    report = build_report(tmp_path)
    assert report["models"]["fake"]["checks"]["strategy_signal"]["status"] == NOT_ENOUGH
    assert report["status"] == NOT_ENOUGH
