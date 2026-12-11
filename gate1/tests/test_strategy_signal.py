"""Check planning and durable resume. Run with pytest gate1/tests/test_strategy_signal.py."""

import json

import pytest

from gate1.strategy_signal import (
    append_row, attempt_totals, build_manifest, read_rows, run_strategy_signal,
)
from gate1.tests.fakes_runner import Attempt, BudgetExceeded, FakeClient


def test_manifest_960_unique_observations_and_deterministic_shuffle():
    first = build_manifest(["m1", "m2"], seed=42)
    assert first["planned"] == len(first["observations"]) == 960
    assert len({item["decision_id"] for item in first["observations"]}) == 960
    assert first == build_manifest(["m1", "m2"], seed=42)
    different = build_manifest(["m1", "m2"], seed=43)
    assert first["observations"] != different["observations"]
    assert {r["decision_id"] for r in first["observations"]} == {r["decision_id"] for r in different["observations"]}
    assert first["seed"] == 42


def test_resume_skips_completed_decisions_without_recounting(tmp_path):
    client = FakeClient(limit=3)
    status = run_strategy_signal(client, tmp_path, ["m1"], samples=1, budget_exception=BudgetExceeded)
    assert status == {"planned": 48, "done": 3, "stopped_reason": "budget_exceeded"}
    original = read_rows(tmp_path / "decisions.jsonl")
    append_row(tmp_path / "decisions.jsonl", next(iter(original.values())))
    resumed = FakeClient()
    status = run_strategy_signal(resumed, tmp_path, ["m1"], samples=1, budget_exception=BudgetExceeded)
    assert len(resumed.calls) == 45
    assert not ({c["context"]["decision_id"] for c in resumed.calls} & original.keys())
    assert status == {"planned": 48, "done": 48, "stopped_reason": None}
    again = FakeClient()
    assert run_strategy_signal(again, tmp_path, ["m1"], samples=1, budget_exception=BudgetExceeded) == status
    assert not again.calls
    row = next(iter(read_rows(tmp_path / "decisions.jsonl").values()))
    assert row["input_tokens"] == 100 and row["output_tokens"] == 40
    assert row["reasoning_tokens"] == 0 and row["call_ids"]


def test_budget_stop_persists_status_and_context(tmp_path):
    client = FakeClient(limit=1)
    result = run_strategy_signal(client, tmp_path, ["m1"], budget_exception=BudgetExceeded)
    assert result == json.loads((tmp_path / "strategy_signal_status.json").read_text())
    assert result["planned"] == 480 and result["done"] == 1
    context = client.calls[0]["context"]
    assert context["purpose"] == "strategy_signal"
    assert len(context["supplied_history"]) == 10
    for key in ("strategy_text_hash", "prompt_template_version", "states_hash"):
        assert len(context[key]) == 64
    assert (tmp_path / "strategy_signal_manifest.json").exists()


def test_resume_rejects_changed_seed_before_calling(tmp_path):
    run_strategy_signal(FakeClient(limit=0), tmp_path, ["m1"], seed=1, budget_exception=BudgetExceeded)
    client = FakeClient()
    with pytest.raises(ValueError, match="specification changed"):
        run_strategy_signal(client, tmp_path, ["m1"], seed=2, budget_exception=BudgetExceeded)
    assert not client.calls


def test_unknown_usage_is_not_zero_and_reasoning_not_added_to_output():
    attempts = [Attempt("a", None, "error", None, None, None, 0, {}),
                Attempt("b", "valid", "ok", 100, 80, 50, 0.01, {})]
    totals = attempt_totals(attempts)
    assert totals["input_tokens"] is None and totals["output_tokens"] is None
    assert totals["call_ids"] == ["a", "b"] and totals["cost_usd"] == 0.01
    assert attempt_totals(attempts[1:])["output_tokens"] == 80


def test_corrupt_journal_is_not_silently_replayed(tmp_path):
    (tmp_path / "decisions.jsonl").write_text('{"decision_id":')
    client = FakeClient()
    with pytest.raises(ValueError, match="Invalid row"):
        run_strategy_signal(client, tmp_path, ["m1"], budget_exception=BudgetExceeded)
    assert not client.calls


def test_logged_unfinished_observation_blocks_replacement_sample(tmp_path):
    item = build_manifest(["m1"])["observations"][0]
    (tmp_path / "attempts.jsonl").write_text(json.dumps({"decision_id": item["decision_id"]}) + "\n")
    client = FakeClient()
    with pytest.raises(RuntimeError, match="Unresolved logged observations"):
        run_strategy_signal(client, tmp_path, ["m1"], budget_exception=BudgetExceeded)
    assert not client.calls
    issues = json.loads((tmp_path / "strategy_signal_resume_issues.json").read_text())
    assert issues["unresolved_decision_ids"] == [item["decision_id"]]
    status = json.loads((tmp_path / "strategy_signal_status.json").read_text())
    assert status["stopped_reason"] == "error:RuntimeError"


@pytest.mark.parametrize("models,samples", [([], 1), (["m1", "m1"], 1), (["m1"], 0)])
def test_bad_plans_rejected(models, samples):
    with pytest.raises(ValueError):
        build_manifest(models, samples)
