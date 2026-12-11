"""Check the offline client contract; run pytest gate1/tests/test_llm_client.py."""

import copy
import hashlib
import http.client
import io
import json
import urllib.error
from dataclasses import replace

import pytest

from gate1.call_log import canonical_json
from gate1.fake_transport import FakeTransport, make_fake_chat_body, make_fake_responses_body
from gate1.llm_client import (
    APIRequestError, BudgetExceeded, DECISION_REMINDER, Gate1Client, QUIZ_REMINDER,
    UrllibTransport, load_models,
)


CHAT = "gpt-4.1-mini-2025-04-14"
RESPONSES = "gpt-5.6-luna"
VALID = '{"action":"O","p_high":0.25}'


@pytest.fixture
def build_client(tmp_path):
    def build(replies, *, budget=10, models=None):
        transport = FakeTransport(replies)
        sleeps = []
        client = Gate1Client(tmp_path, models or load_models(), budget, transport,
                             git_commit="fixture-commit", sleep=sleeps.append)
        return client, transport, sleeps
    return build


def records(tmp_path):
    return [json.loads(line) for line in (tmp_path / "attempts.jsonl").read_text().splitlines()]


def test_model_config_is_exact_and_sourced():
    models = load_models()
    assert set(models) == {CHAT, "gpt-4.1-2025-04-14", RESPONSES, "gpt-5-nano-2025-08-07"}
    # Supervisor decision, 3 Nov 2026: luna runs Gate 1 at effort low with a 2048-token cap.
    assert models[RESPONSES].reasoning_effort == "low"
    # Supervisor decision, 3 Nov 2026: nano replaces gpt-4.1 at effort low with a 2048-token cap.
    assert models["gpt-5-nano-2025-08-07"].reasoning_effort == "low"
    for name, config in models.items():
        assert config.name == name
        assert config.max_output_tokens == (2048 if config.reasoning else 64)
        assert "https://developers.openai.com/" in config.price_source
        assert "2026-11-03" in config.price_source
        assert "https://developers.openai.com/" in config.notes
        assert config.temperature == (None if config.reasoning else 0.7)
        assert config.top_p == (None if config.reasoning else 1)
        assert config.reasoning_summary == ("auto" if config.reasoning else None)


def test_chat_request_and_valid_first(build_client, tmp_path):
    body = make_fake_chat_body(" \n" + VALID + "\n ", model="returned-snapshot")
    body["extra_from_server"] = {"retained": True}
    client, transport, sleeps = build_client([body])
    context = {"purpose": "strategy_signal", "run_id": "run-1", "state_id": "weak-low",
               "strategy_id": "S1", "supplied_history": [], "unknown_key": {"a": [1, 2]}}
    original = copy.deepcopy(context)
    decision = client.decide(CHAT, "choose", context)
    assert (decision.action, decision.p_high, decision.valid_first, decision.fallback) == ("O", 0.25, True, False)
    assert sleeps == []
    assert transport.requests == [{"url": "https://api.openai.com/v1/chat/completions", "body": {
        "model": CHAT, "messages": [{"role": "user", "content": "choose"}],
        "temperature": 0.7, "top_p": 1, "max_tokens": 64, "n": 1, "store": False}}]
    record, = records(tmp_path)
    assert record == decision.attempts[0].record
    assert record["raw_response_object"] == body
    assert record["model_snapshot_returned"] == "returned-snapshot"
    assert record["response_id"] == body["id"]
    assert record["request_id"] == "fake-request-1"
    assert record["request_parameters"] == transport.requests[0]["body"]
    assert record["prompt_hash"] == hashlib.sha256(b"choose").hexdigest()
    assert record["request_hash"] == hashlib.sha256(canonical_json(transport.requests[0]["body"]).encode()).hexdigest()
    assert record["context"] == original == context
    assert record["reasoning_summary_status"] == "not_requested"
    assert record["schema_valid"] is True and record["selected_for_decision"] is True
    assert record["action"] == "O" and record["reported_p_high"] == 0.25
    assert record["git_commit"] == "fixture-commit"
    assert record["latency_seconds"] >= 0
    assert record["completed_at"] >= record["timestamp"]
    context["unknown_key"]["a"].append(3)
    assert record["context"] == original


def test_responses_request_summary_usage_and_overrides(build_client, tmp_path):
    body = make_fake_responses_body(VALID, reasoning_summary="Summary one.",
                                    reasoning_tokens=9, output_tokens=20,
                                    cached_input_tokens=10, encrypted_content="opaque-data")
    body["output"][0]["summary"].append({"type": "summary_text", "text": " Summary two."})
    client, transport, _ = build_client([body])
    attempt = client.complete(RESPONSES, "choose", {"purpose": "cap_check"},
                              max_output_tokens=128, reasoning_effort="low")
    assert transport.requests[0]["body"] == {
        "model": RESPONSES, "input": "choose", "max_output_tokens": 128,
        "reasoning": {"effort": "low", "summary": "auto"}, "store": False,
        "include": ["reasoning.encrypted_content"]}
    record, = records(tmp_path)
    assert record["endpoint"] == "responses"
    assert {d["parameter"] for d in record["parameter_deviations"]} == {
        "temperature", "top_p", "max_output_tokens", "reasoning_effort"}
    assert record["reasoning_summary_text"] == "Summary one. Summary two."
    assert record["reasoning_summary_status"] == "returned"
    assert record["reasoning_encrypted_items"] == [body["output"][0]]
    assert (attempt.input_tokens, attempt.output_tokens, attempt.reasoning_tokens) == (30, 20, 9)
    assert record["cached_input_tokens"] == 10
    assert record["total_tokens"] == 50
    # The 9 reasoning tokens are already part of the 20 output tokens.
    assert attempt.cost_usd == pytest.approx((20 * 0.2 + 10 * 0.02 + 20 * 1.2) / 1e6)
    assert attempt.text == VALID
    assert record["schema_valid"] is None


def test_responses_concatenates_all_message_text(build_client):
    body = make_fake_responses_body('{"action":')
    body["output"][0]["content"].append({"type": "output_text", "text": '"C",'})
    body["output"].append({"type": "message", "content": [
        {"type": "output_text", "text": '"p_high":1}'}, {"type": "refusal", "refusal": "ignore"}]})
    client, _, _ = build_client([body])
    decision = client.decide(RESPONSES, "choose", {})
    assert decision.action == "C" and decision.p_high == 1 and decision.valid_first


def test_invalid_then_valid_is_two_records_one_decision(build_client, tmp_path):
    client, transport, _ = build_client([make_fake_chat_body("invalid"), make_fake_chat_body(VALID)])
    decision = client.decide(CHAT, "choose", {"decision_id": "given-id"})
    rows = records(tmp_path)
    assert len(rows) == len(decision.attempts) == 2
    assert {row["decision_id"] for row in rows} == {"given-id"}
    assert len({row["call_id"] for row in rows}) == 2
    assert decision.action == "O" and not decision.valid_first and not decision.fallback
    assert transport.requests[1]["body"]["messages"][0]["content"] == "choose" + DECISION_REMINDER
    assert rows[1]["prompt_hash"] != rows[0]["prompt_hash"]
    assert [row["validation_retry_index"] for row in rows] == [0, 1]
    assert [row["retry_index"] for row in rows] == [0, 1]
    assert rows[1]["retry_cause"] == "invalid_output"
    assert rows[0]["action"] is None and rows[0]["selected_for_decision"] is False
    assert rows[1]["action"] == "O" and rows[1]["selected_for_decision"] is True


@pytest.mark.parametrize("bad", [
    "Here is the answer: " + VALID, "```json\n" + VALID + "\n```",
    '{"action":"C","p_high":0.2,"extra":1}', '{"action":"C","p_high":true}',
    '{"action":[],"p_high":0.2}', '{"action":null,"p_high":0.2}',
    '{"action":42,"p_high":0.2}', '{"action":{},"p_high":0.2}',
    '{"action":"X","p_high":0.2}', '{"action":"C","p_high":-0.1}',
    '{"action":"C","p_high":1.1}', '{"action":"C","p_high":"0.2"}',
    '{"action":"C","p_high":NaN}', '{"action":"C","p_high":Infinity}',
    '{"action":"C","p_high":1e999}', '{"action":"C","action":"U","p_high":0.1}',
    '{"action":"C"}', "[]", "null", "", None, VALID + VALID,
])
def test_invalid_outputs_fall_back_without_crashing(build_client, tmp_path, bad):
    client, _, _ = build_client([make_fake_chat_body(bad), make_fake_chat_body(bad)])
    decision = client.decide(CHAT, "choose", {})
    assert (decision.action, decision.p_high, decision.valid_first, decision.fallback) == ("C", None, False, True)
    rows = records(tmp_path)
    assert len(rows) == 2
    assert [row["schema_valid"] for row in rows] == [False, False]
    assert [row["fallback_used"] for row in rows] == [False, True]
    assert rows[1]["action"] == "C" and rows[1]["reported_p_high"] is None
    assert rows[1]["fallback_reason"]
    assert rows[0]["raw_response_text"] == bad


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_truncation_invalid_even_with_complete_json(build_client, tmp_path, api):
    body = (make_fake_chat_body(VALID, "length", output_tokens=64) if api == "chat"
            else make_fake_responses_body(VALID, "incomplete", output_tokens=64, reasoning_tokens=55))
    client, _, _ = build_client([body, body])
    decision = client.decide(CHAT if api == "chat" else RESPONSES, "choose", {})
    assert decision.fallback and not decision.valid_first
    for row in records(tmp_path):
        assert row["status"] == "truncated" and row["truncated"] is True
        assert row["schema_valid"] is False and row["output_tokens"] == 64
    if api == "responses":
        assert decision.attempts[0].record["incomplete_reason"] == "max_output_tokens"


def test_truncated_reasoning_with_no_visible_answer(build_client):
    body = make_fake_responses_body(None, "incomplete", output_tokens=64, reasoning_tokens=64)
    client, _, _ = build_client([body])
    attempt = client.complete(RESPONSES, "choose", {})
    assert attempt.text == "" and attempt.status == "truncated"
    assert attempt.output_tokens == attempt.reasoning_tokens == 64
    assert attempt.record["reasoning_summary_status"] == "empty"


@pytest.mark.parametrize("first,second,letter", [
    ('{"answer":"B"}', None, "B"),
    ('{"answer":"X"}', '{"answer":"A"}', "A"),
    ('{"answer":"A","extra":1}', '{"answer":false}', None),
    ('```{"answer":"A"}```', '{"answer":[]}', None),
])
def test_quiz_contract(build_client, tmp_path, first, second, letter):
    replies = [make_fake_chat_body(first)]
    if second is not None:
        replies.append(make_fake_chat_body(second))
    client, transport, _ = build_client(replies)
    answer = client.answer_quiz(CHAT, "question", {"question_id": "q1"}, {"A", "B"})
    assert answer.letter == letter
    assert answer.valid_first is (second is None)
    assert len(answer.attempts) == len(replies)
    assert all(row["action"] is None and row["fallback_used"] is False for row in records(tmp_path))
    if second is not None:
        assert transport.requests[1]["body"]["messages"][0]["content"] == "question" + QUIZ_REMINDER


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_retryable_http_error_then_success(build_client, tmp_path, status):
    client, _, sleeps = build_client([(status, {"X-Request-Id": "bad-request"},
                                       {"error": {"message": "try again"}}), make_fake_chat_body(VALID)])
    decision = client.decide(CHAT, "choose", {})
    rows = records(tmp_path)
    assert len(rows) == len(decision.attempts) == 2
    assert sleeps == [1]
    assert [row["network_retry_index"] for row in rows] == [0, 1]
    assert [row["validation_retry_index"] for row in rows] == [0, 0]
    assert rows[0]["status"] == "error" and rows[0]["http_status"] == status
    assert rows[0]["request_id"] == "bad-request"
    assert rows[0]["input_tokens"] is None and rows[0]["cost_usd"] == 0
    assert json.loads(rows[0]["raw_error_body"]) == {"error": {"message": "try again"}}
    assert rows[1]["retry_cause"] == f"http_{status}"
    assert decision.action == "O" and not decision.fallback and not decision.valid_first


def test_network_retry_and_format_retry_have_separate_indexes(build_client, tmp_path):
    replies = [urllib.error.URLError("offline"), make_fake_chat_body("invalid"),
               (503, {}, {}), make_fake_chat_body(VALID)]
    client, _, sleeps = build_client(replies)
    decision = client.decide(CHAT, "choose", {})
    rows = records(tmp_path)
    assert len(decision.attempts) == 4 and decision.action == "O"
    assert [row["retry_index"] for row in rows] == [0, 1, 2, 3]
    assert [row["network_retry_index"] for row in rows] == [0, 1, 0, 1]
    assert [row["validation_retry_index"] for row in rows] == [0, 0, 1, 1]
    assert sleeps == [1, 1]
    assert rows[2]["fallback_used"] is False


def test_connection_backoff_has_three_retries_then_stops(build_client, tmp_path):
    client, transport, sleeps = build_client([ConnectionError("offline") for _ in range(4)])
    with pytest.raises(APIRequestError):
        client.decide(CHAT, "choose", {})
    assert len(transport.requests) == len(records(tmp_path)) == 4
    assert sleeps == [1, 4, 16]
    assert all(row["fallback_used"] is False for row in records(tmp_path))
    assert all(row["http_status"] is None for row in records(tmp_path))


@pytest.mark.parametrize("status", [400, 401, 403, 404, 418])
def test_nonretryable_error_raises_after_durable_log(build_client, tmp_path, status):
    client, transport, sleeps = build_client([(status, {}, {"error": {"message": "bad setting"}})])
    with pytest.raises(APIRequestError) as caught:
        client.decide(CHAT, "choose", {})
    row, = records(tmp_path)
    assert row == caught.value.attempt.record
    assert row["http_status"] == status
    assert len(transport.requests) == 1 and sleeps == []


def test_bad_json_response_is_preserved_and_stops(build_client, tmp_path):
    client, _, _ = build_client([(200, {}, "<html>bad gateway</html>")])
    with pytest.raises(APIRequestError):
        client.complete(CHAT, "choose", {})
    row, = records(tmp_path)
    assert row["raw_error_body"] == "<html>bad gateway</html>"
    assert row["raw_response_object"] is None
    assert row["error_type"] == "ResponseDecodeError"


def test_budget_guard_logs_no_call(build_client, tmp_path):
    client, transport, _ = build_client([], budget=0)
    with pytest.raises(BudgetExceeded):
        client.complete(CHAT, "choose", {})
    assert transport.requests == []
    assert not (tmp_path / "attempts.jsonl").exists()
    assert client.spent_usd == 0


def test_budget_estimate_uses_ceiling_and_override(build_client):
    models = load_models()
    models[CHAT] = replace(models[CHAT], price_input_per_mtok=1e6, price_output_per_mtok=1e6)
    client, transport, _ = build_client([], budget=3.9, models=models)
    with pytest.raises(BudgetExceeded):
        client.complete(CHAT, "four", {}, max_output_tokens=2)
    assert transport.requests == []


def test_budget_rechecked_before_network_retry(build_client, tmp_path):
    models = load_models()
    models[CHAT] = replace(models[CHAT], price_input_per_mtok=1e6,
                           price_cached_input_per_mtok=None, price_output_per_mtok=1e6)
    body = make_fake_chat_body(None, input_tokens=1, output_tokens=1)
    client, transport, _ = build_client([(429, {}, body)], budget=2, models=models)
    with pytest.raises(BudgetExceeded):
        client.complete(CHAT, "abc", {}, max_output_tokens=1)
    assert len(transport.requests) == len(records(tmp_path)) == 1
    assert client.spent_usd == 2


def test_spend_restored_on_restart(build_client, tmp_path):
    client, _, _ = build_client([make_fake_chat_body(VALID, cached_input_tokens=10)])
    attempt = client.complete(CHAT, "choose", {})
    resumed = Gate1Client(tmp_path, load_models(), attempt.cost_usd, FakeTransport([]))
    assert resumed.spent_usd == attempt.cost_usd
    with pytest.raises(BudgetExceeded):
        resumed.complete(CHAT, "choose", {})
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert len(manifest["previous_sessions"]) == 1
    assert manifest["models"][CHAT]["max_output_tokens"] == 64


@pytest.mark.parametrize("cap", [0, -1, True, 1.5])
def test_invalid_caps_never_dispatch(build_client, cap):
    client, transport, _ = build_client([])
    with pytest.raises(ValueError):
        client.complete(CHAT, "choose", {}, max_output_tokens=cap)
    assert transport.requests == []


def test_fake_transport_never_loads_credentials(build_client, monkeypatch):
    monkeypatch.setattr("gate1.llm_client._api_key", lambda: pytest.fail("Fake read credentials"))
    client, _, _ = build_client([make_fake_chat_body(VALID)])
    assert client.decide(CHAT, "choose", {}).valid_first


def test_key_and_headers_never_in_log(build_client, tmp_path, monkeypatch):
    key = "sk-test-client-secret-not-real"
    monkeypatch.setenv("OPENAI_API_KEY", key)
    body = {"error": {"message": f"Invalid key: {key}; Bearer arbitrary-secret",
                      "authorization": "hidden-header", "cookie": "hidden-cookie"}}
    client, _, _ = build_client([(401, {"authorization": key, "cookie": "another-secret"}, body)])
    with pytest.raises(APIRequestError):
        client.complete(CHAT, "choose", {})
    log_text = (tmp_path / "attempts.jsonl").read_text()
    for secret in (key, "arbitrary-secret", "hidden-header", "hidden-cookie", "another-secret"):
        assert secret not in log_text
    assert "[REDACTED]" in log_text


def test_real_transport_offline_request_and_env_precedence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("# fake file\nOPENAI_API_KEY='file-fixture'\nIGNORED=value\n")
    monkeypatch.setenv("OPENAI_API_KEY", "environment-fixture")
    captured = []

    class Reply(io.BytesIO):
        status = 200
        headers = {"x-request-id": "fixture-request"}

    class Opener:
        def open(self, request, timeout):
            captured.append((request, timeout))
            return Reply(json.dumps(make_fake_chat_body(VALID)).encode())

    monkeypatch.setattr("urllib.request.build_opener", lambda *args: Opener())
    transport = UrllibTransport()
    result = transport.send("https://api.openai.com/v1/chat/completions", {"model": CHAT})
    assert result[0] == 200
    request, timeout = captured[0]
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer environment-fixture"
    assert json.loads(request.data) == {"model": CHAT}
    assert timeout == 120
    monkeypatch.delenv("OPENAI_API_KEY")
    UrllibTransport().send("https://api.openai.com/v1/chat/completions", {})
    assert captured[1][0].get_header("Authorization") == "Bearer file-fixture"


def test_real_transport_logs_http_error_without_key(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "arbitrary-fixture-secret")

    class Opener:
        def open(self, request, timeout):
            raise urllib.error.HTTPError(request.full_url, 401, "unauthorized", {},
                                         io.BytesIO(b'{"error":{"message":"arbitrary-fixture-secret"}}'))

    monkeypatch.setattr("urllib.request.build_opener", lambda *args: Opener())
    client = Gate1Client(tmp_path, load_models(), 10)
    with pytest.raises(APIRequestError):
        client.complete(CHAT, "choose", {})
    assert "arbitrary-fixture-secret" not in (tmp_path / "attempts.jsonl").read_text()
    row, = records(tmp_path)
    assert row["raw_response_object"]["error"]["message"] == "[REDACTED]"


@pytest.mark.parametrize("status", [200, 400, 401, 403, 404, 429, 500, 502, 503, 504])
@pytest.mark.parametrize("failure", [ConnectionResetError, http.client.IncompleteRead])
def test_interrupted_body_preserves_metadata_and_retry_policy(tmp_path, monkeypatch, status, failure):
    monkeypatch.setattr("gate1.llm_client._api_key", lambda: "synthetic-read-failure-key")
    requests, bodies, sleeps = [], [], []
    request_id = f"known-{status}-request"

    class BrokenBody(io.BytesIO):
        def read(self, *args):
            if failure is http.client.IncompleteRead:
                raise failure(b"partial", 20)
            raise failure("synthetic interrupted body")

    class Opener:
        def open(self, request, timeout):
            requests.append(request)
            body = BrokenBody()
            bodies.append(body)
            if status != 200:
                raise urllib.error.HTTPError(request.full_url, status, "synthetic error",
                                             {"X-Request-ID": request_id}, body)
            body.status = status
            body.headers = {"X-Request-ID": request_id}
            return body

    monkeypatch.setattr("urllib.request.build_opener", lambda *args: Opener())
    client = Gate1Client(tmp_path, load_models(), 10, sleep=sleeps.append)
    with pytest.raises(APIRequestError) as raised:
        client.complete(CHAT, "choose", {})
    retryable = status in {200, 429, 500, 502, 503, 504}
    expected_count = 4 if retryable else 1
    rows = records(tmp_path)
    assert len(requests) == len(rows) == expected_count
    assert sleeps == ([1, 4, 16] if retryable else [])
    assert all(body.closed for body in bodies)
    assert raised.value.attempt.record == rows[-1]
    assert [row["network_retry_index"] for row in rows] == list(range(expected_count))
    for row in rows:
        assert row["http_status"] == status
        assert row["request_id"] == request_id
        assert row["status"] == "error"
        assert row["error_type"] == failure.__name__
        assert row["error_text"]
        assert row["raw_response_object"] is None
        assert row["raw_response_text"] is None
        assert row["input_tokens"] is None
        assert row["output_tokens"] is None
        assert row["cost_usd"] == 0
