"""Check durable attempt logs; run pytest gate1/tests/test_call_log.py."""

import json

import pytest

from gate1.call_log import CallLog, SCHEMA_KEYS, empty_record
from gate1.fake_transport import FakeTransport, make_fake_chat_body, make_fake_responses_body
from gate1.llm_client import APIRequestError, Gate1Client, load_models


def test_every_record_has_the_complete_schema_and_null_reasons(tmp_path):
    fake = FakeTransport([make_fake_chat_body("bad"), make_fake_chat_body("bad"),
                          make_fake_responses_body("{}"), (401, {}, {"error": {}})])
    client = Gate1Client(tmp_path, load_models(), 10, fake)
    client.decide("gpt-4.1-mini-2025-04-14", "choose", {})
    client.complete("gpt-5.6-luna", "diagnostic", {})
    with pytest.raises(APIRequestError):
        client.complete("gpt-4.1-mini-2025-04-14", "choose", {})
    rows = [json.loads(line) for line in (tmp_path / "attempts.jsonl").read_text().splitlines()]
    assert len(rows) == 4
    for row in rows:
        assert set(row) == SCHEMA_KEYS
        assert set(row["null_reasons"]) == {key for key, value in row.items() if value is None}
        assert all(row["null_reasons"].values())
        assert row["outcome_status"] == "not_applicable"
        assert row["python_version"]


def test_flush_and_fsync_before_attempt_returns(tmp_path, monkeypatch):
    log = CallLog(tmp_path)
    synchronized = []

    def fsync(fd):
        # Reading through a separate file proves the Python buffer was flushed.
        synchronized.append(json.loads(log.path.read_text()))

    monkeypatch.setattr("gate1.call_log.os.fsync", fsync)
    record = empty_record({})
    record.update(call_id="one", cost_usd=0.25)
    log.append(record)
    assert synchronized == [record]
    assert log.spent_usd == 0.25


def test_log_failure_stops_client_before_another_http_attempt(tmp_path, monkeypatch):
    fake = FakeTransport([make_fake_chat_body("invalid"), make_fake_chat_body("invalid")])
    client = Gate1Client(tmp_path, load_models(), 10, fake)

    def fail(fd):
        raise OSError("simulated disk failure")

    monkeypatch.setattr("gate1.call_log.os.fsync", fail)
    with pytest.raises(OSError, match="simulated disk failure"):
        client.decide("gpt-4.1-mini-2025-04-14", "choose", {})
    assert len(fake.requests) == 1
    with pytest.raises(RuntimeError, match="Call log failed"):
        client.complete("gpt-4.1-mini-2025-04-14", "choose", {})
    assert len(fake.requests) == 1


@pytest.mark.parametrize("text", [
    '{"cost_usd":', '{"cost_usd":-1}\n', '{"cost_usd":NaN}\n',
    '{"cost_usd":true}\n', '{"cost_usd":null}\n',
])
def test_corrupt_cost_log_refuses_restart(tmp_path, text):
    (tmp_path / "attempts.jsonl").write_text(text)
    with pytest.raises(ValueError):
        CallLog(tmp_path)


def test_manifest_written_once_per_client_and_keeps_prior_session(tmp_path, monkeypatch):
    syncs = []
    monkeypatch.setattr("gate1.call_log.os.fsync", lambda fd: syncs.append(fd))
    fake = FakeTransport([make_fake_chat_body("{}")])
    client = Gate1Client(tmp_path, load_models(), 10, fake, git_commit="test-commit")
    manifest_before = (tmp_path / "manifest.json").read_text()
    client.complete("gpt-4.1-mini-2025-04-14", "choose", {})
    assert (tmp_path / "manifest.json").read_text() == manifest_before
    assert len(syncs) == 2
    manifest = json.loads(manifest_before)
    assert manifest["git_commit"] == "test-commit"
    assert manifest["budget_usd"] == 10 and manifest["start_time"]
    assert set(manifest["models"]) == set(load_models())
