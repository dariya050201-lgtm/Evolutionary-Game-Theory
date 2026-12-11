"""Check cap recommendations and smoke flow. Run with pytest gate1/tests/test_cap_check.py."""

import json

import pytest

from gate1.cap_check import recommended_cap, run_cap_check, token_summary, valid_decision_text
from gate1.smoke import run_smoke
from gate1.tests.fakes_runner import BudgetExceeded, FakeClient


@pytest.mark.parametrize("counts,expected", [([40], 64), ([52], 128), ([100], 128),
                                           ([103], 256), ([250], 512), ([800], 1024),
                                           ([1000], 2048), ([1700], "insufficient"),
                                           ([], "insufficient"), ([None], "insufficient")])
def test_recommendation_thresholds(counts, expected):
    assert recommended_cap(counts) == expected


def test_truncated_large_call_always_insufficient():
    assert recommended_cap([10], truncated=True) == "insufficient"


def test_percentile_interpolates_and_preserves_unknown():
    assert token_summary([0, 100, None]) == {"n_known": 2, "max": 100, "p95": 95.0}
    assert token_summary([None]) == {"n_known": 0, "max": None, "p95": None}


@pytest.mark.parametrize("text", ['{"action":[],"p_high":0.5}', '{"action":null,"p_high":0.5}',
                                  '{"action":"C","p_high":true}', '{"action":"C","p_high":1.1}',
                                  '{"action":"C","p_high":NaN}', '{"action":"C","p_high":0.5,"extra":0}',
                                  '{"action":"O","action":"C","p_high":0.5}',
                                  '```json\n{"action":"C","p_high":0.5}\n```', None])
def test_strict_visible_text_validation(text):
    assert not valid_decision_text(text)


def test_valid_json_whitespace():
    assert valid_decision_text(' \n{"action":"U","p_high":0} \n')


def test_reasoning_variants_and_resume_do_not_double_count_reasoning(tmp_path):
    client = FakeClient(reasoning=True, tokens=100)
    report = run_cap_check(client, tmp_path, ["m1"], budget_exception=BudgetExceeded)
    assert report["done"] == report["planned"] == 48
    assert {variant["variant"] for variant in report["variants"]} == {"minimal", "low"}
    assert {c["max_output_tokens"] for c in client.calls} == {64, 2048}
    for variant in report["variants"]:
        assert variant["n_at_64"] == variant["n_at_large_cap"] == 12
        assert variant["recommended_cap"] == 128
        assert variant["output_tokens_at_large_cap"]["max"] == 100
        assert variant["reasoning_tokens_at_large_cap"]["max"] == 50
        assert variant["validity_rate_at_64"] == 1
    assert json.loads((tmp_path / "cap_report.json").read_text()) == report
    assert "Recommended cap: 128" in (tmp_path / "cap_report.md").read_text()
    repeated = FakeClient(reasoning=True, tokens=100)
    assert run_cap_check(repeated, tmp_path, ["m1"], budget_exception=BudgetExceeded) == report
    assert not repeated.calls


def test_nonreasoning_large_cap_and_truncation_report(tmp_path):
    client = FakeClient(truncated=True)
    report = run_cap_check(client, tmp_path, ["m1"], budget_exception=BudgetExceeded)
    assert len(client.calls) == 24
    assert {call["max_output_tokens"] for call in client.calls} == {64, 256}
    assert all(call["reasoning_effort"] is None for call in client.calls)
    variant = report["variants"][0]
    assert variant["truncation_rate_at_64"] == variant["truncation_rate_at_large_cap"] == 1
    assert variant["validity_rate_at_64"] == 0
    assert variant["recommended_cap"] == "insufficient"


def test_budget_stop_writes_partial_report(tmp_path):
    report = run_cap_check(FakeClient(limit=3), tmp_path, ["m1"], budget_exception=BudgetExceeded)
    assert report["done"] == 3 and report["stopped_reason"] == "budget_exceeded"
    assert report["variants"][0]["recommended_cap"] == "insufficient"
    assert (tmp_path / "cap_report.md").exists()


def test_duplicate_efforts_are_run_once(tmp_path):
    report = run_cap_check(FakeClient(reasoning=True, effort="low"), tmp_path, ["m1"],
                           budget_exception=BudgetExceeded)
    assert report["planned"] == 24 and len(report["variants"]) == 1


def test_smoke_shares_client_and_writes_report_after_budget_stop(tmp_path, monkeypatch):
    report_calls = []
    monkeypatch.setattr("gate1.smoke.optional_gate_report", lambda path: report_calls.append(path) or {})
    client = FakeClient(limit=25)
    status = run_smoke(client, tmp_path, ["m1"], budget_exception=BudgetExceeded)
    assert list(status["steps"]) == ["cap_check", "comprehension"]
    assert status["steps"]["comprehension"]["done"] == 1
    assert status["stopped_reason"] == "budget_exceeded"
    assert status["spent_usd"] == pytest.approx(0.025)
    assert report_calls == [tmp_path]
    assert not (tmp_path / "decisions.jsonl").exists()


def test_smoke_all_steps_with_fake_client(tmp_path, monkeypatch):
    monkeypatch.setattr("gate1.smoke.optional_gate_report", lambda path: {})
    client = FakeClient()
    status = run_smoke(client, tmp_path, ["m1"], budget_exception=BudgetExceeded)
    assert {name: value["done"] for name, value in status["steps"].items()} == {
        "cap_check": 24, "comprehension": 40, "strategy_signal": 96}
    assert len(client.calls) == 160 and status["stopped_reason"] is None


def test_smoke_skip_cap_check(tmp_path, monkeypatch):
    monkeypatch.setattr("gate1.smoke.optional_gate_report", lambda path: None)
    client = FakeClient()
    status = run_smoke(client, tmp_path, ["m1"], skip_cap_check=True, budget_exception=BudgetExceeded)
    assert len(client.calls) == 136 and "cap_check" not in status["steps"]
    assert status["gate_report_written"] is False


def test_fatal_client_failure_is_reported_and_raised(tmp_path, monkeypatch):
    class FailedClient(FakeClient):
        def complete(self, *args, **kwargs):
            raise RuntimeError("Offline transport failed")
    reports = []
    monkeypatch.setattr("gate1.smoke.optional_gate_report", lambda path: reports.append(path) or {})
    with pytest.raises(RuntimeError, match="Offline transport failed"):
        run_smoke(FailedClient(), tmp_path, ["m1"], budget_exception=BudgetExceeded)
    assert reports == [tmp_path]
    status = json.loads((tmp_path / "smoke_status.json").read_text())
    assert status["stopped_reason"] == "error:RuntimeError"


def test_optional_report_refreshes_cached_analysis(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from gate1.smoke import optional_gate_report
    (tmp_path / "signal_report.json").write_text("{}")
    calls = []
    modules = {
        "gate1.gate_report": SimpleNamespace(build_report=lambda path: calls.append("report") or {}),
        "gate1.analyze_signal": SimpleNamespace(analyze=lambda path: calls.append("analyze")),
    }
    monkeypatch.setattr("gate1.smoke.importlib.import_module", lambda name: modules[name])
    assert optional_gate_report(tmp_path) == {}
    assert calls == ["analyze", "report"]
