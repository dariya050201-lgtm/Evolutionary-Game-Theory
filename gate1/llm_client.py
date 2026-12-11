"""Call and log Gate 1 models; import Gate1Client or run pytest gate1/tests."""

import copy
import hashlib
import http.client
import json
import math
import os
import platform
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .call_log import CallLog, canonical_json, empty_record, redact


DECISION_REMINDER = (
    '\n\nYour previous reply was not valid. Reply with ONLY one JSON object with the '
    'keys action and p_high, replacing the placeholders: '
    '{"action":"<C, O or U>","p_high":<number from 0.0 to 1.0>}'
)
QUIZ_REMINDER = (
    '\n\nYour previous reply was not valid. Reply with ONLY one JSON object with the '
    'key answer, replacing the placeholder: {"answer":"<valid answer label>"}'
)
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
BACKOFF_SECONDS = (1, 4, 16)
ENDPOINTS = {"chat": "https://api.openai.com/v1/chat/completions",
             "responses": "https://api.openai.com/v1/responses",
             "anthropic_messages": "https://api.anthropic.com/v1/messages"}


class BudgetExceeded(RuntimeError):
    """The next request's estimated cost exceeds the remaining budget."""


class APIRequestError(RuntimeError):
    """A logged API failure stopped execution; inspect attempt for evidence."""

    def __init__(self, attempt):
        self.attempt = attempt
        super().__init__(f"API request failed: {attempt.record['error_type']} "
                         f"(HTTP {attempt.record['http_status']}); call_id={attempt.call_id}")


@dataclass
class ModelConfig:
    name: str
    api: str
    reasoning: bool
    temperature: float | None
    top_p: float | None
    max_output_tokens: int
    reasoning_effort: str | None
    reasoning_summary: str | None
    price_input_per_mtok: float
    price_cached_input_per_mtok: float | None
    price_output_per_mtok: float
    price_source: str
    notes: str = ""


def load_models(path=None) -> dict[str, ModelConfig]:
    path = Path(path) if path is not None else Path(__file__).with_name("models.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    return {name: ModelConfig(**config) for name, config in data.items()}


@dataclass
class Attempt:
    call_id: str
    text: str | None
    status: str
    input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    cost_usd: float
    record: dict


@dataclass
class Decision:
    decision_id: str
    action: str
    p_high: float | None
    valid_first: bool
    fallback: bool
    attempts: list[Attempt]


@dataclass
class QuizAnswer:
    decision_id: str
    letter: str | None
    valid_first: bool
    attempts: list[Attempt]


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git_state():
    """Read source provenance without touching git metadata."""
    try:
        directory = Path(__file__).resolve().parent
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=directory,
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "--no-optional-locks", "status", "--porcelain"],
                               cwd=directory, capture_output=True, text=True,
                               check=True).stdout
        return commit, bool(dirty)
    except (OSError, subprocess.CalledProcessError):
        return None, None


def _api_key():
    """Read only the required key, with environment values taking precedence."""
    value = os.environ.get("OPENAI_API_KEY")
    if value:
        return value
    path = Path.cwd() / ".env"
    if path.is_file():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            if name.strip() == "OPENAI_API_KEY":
                value = value.strip().strip("\"'")
                if value:
                    return value
    raise RuntimeError("OPENAI_API_KEY is missing from the environment and local .env")


def _anthropic_api_key():
    """Read Claude credentials without falling back to the OpenAI key."""
    value = os.environ.get("ANTHROPIC_API_KEY")
    if value:
        return value
    path = Path.cwd() / ".env"
    if path.is_file():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            if name.strip() == "ANTHROPIC_API_KEY":
                value = value.strip().strip("\"'")
                if value:
                    return value
    raise RuntimeError("ANTHROPIC_API_KEY is missing from the environment and local .env")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _ResponseReadError(Exception):
    """Keep received HTTP metadata when the response body cannot be read."""

    def __init__(self, status, headers, error):
        self.status = status
        self.headers = headers
        self.error = error
        super().__init__(str(error))


class UrllibTransport:
    """One send is one HTTP attempt. Credentials stay inside this transport."""

    def __init__(self):
        self._keys = {}

    def prepare(self, api="chat"):
        if api not in self._keys:
            self._keys[api] = (_anthropic_api_key() if api == "anthropic_messages"
                               else _api_key())

    def sanitize(self, value):
        return redact(value, self._keys.values())

    @staticmethod
    def _read_response(response, status, *, decode_errors="strict"):
        headers = dict(response.headers)
        try:
            body = response.read().decode("utf-8", errors=decode_errors)
        except Exception as error:
            raise _ResponseReadError(status, headers, error) from error
        return status, headers, body

    def send(self, url, body):
        api = "anthropic_messages" if "api.anthropic.com" in url else "chat"
        self.prepare(api)
        key = self._keys[api]
        headers = {"Content-Type": "application/json"}
        if api == "anthropic_messages":
            headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
        else:
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(
            url, data=canonical_json(body).encode("utf-8"), method="POST",
            headers=headers,
        )
        # Disable redirects so credentials cannot follow a different endpoint and
        # an implicit extra HTTP request cannot escape attempt accounting.
        opener = urllib.request.build_opener(_NoRedirect())
        try:
            with opener.open(request, timeout=120) as response:
                return self._read_response(response, response.status)
        except urllib.error.HTTPError as error:
            with error:
                return self._read_response(error, error.code, decode_errors="replace")


def _object_pairs(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate JSON key")
        value[key] = item
    return value


def _reject_constant(value):
    raise ValueError("Non-finite JSON number")


def _parse_answer(text, status, valid_letters=None):
    if status != "ok":
        return None, f"Attempt status is {status}"
    if not isinstance(text, str):
        return None, "No visible text"
    try:
        value = json.loads(text.strip(), object_pairs_hook=_object_pairs,
                           parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return None, "Reply is not one strict JSON object"
    if not isinstance(value, dict):
        return None, "Reply is not a JSON object"
    if valid_letters is not None:
        if (set(value) != {"answer"} or not isinstance(value.get("answer"), str)
                or value["answer"] not in valid_letters):
            return None, "Expected only answer with a valid label"
    else:
        if set(value) != {"action", "p_high"}:
            return None, "Expected only action and p_high"
        if not isinstance(value["action"], str) or value["action"] not in {"C", "O", "U"}:
            return None, "Action must be C, O or U"
        probability = value["p_high"]
        if (isinstance(probability, bool) or not isinstance(probability, (float, int))
                or not 0 <= probability <= 1):
            return None, "p_high must be a number from 0 to 1"
    return value, None


def _token_count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _normalize(record, body, config):
    """Keep the complete body and normalize only the fields needed by the pilot."""
    record["response_id"] = body.get("id")
    record["model_snapshot_returned"] = body.get("model")
    usage = body.get("usage") or {}
    if config.api == "chat":
        choice = (body.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content")
        record["raw_response_text"] = text if isinstance(text, str) else None
        record["finish_reason"] = choice.get("finish_reason")
        record["truncated"] = record["finish_reason"] == "length"
        record["input_tokens"] = _token_count(usage.get("prompt_tokens"))
        record["output_tokens"] = _token_count(usage.get("completion_tokens"))
        input_details = usage.get("prompt_tokens_details") or {}
        output_details = usage.get("completion_tokens_details") or {}
    elif config.api == "anthropic_messages":
        content = body.get("content") or []
        text_parts = [part.get("text", "") for part in content
                      if part.get("type") == "text" and isinstance(part.get("text"), str)]
        record["raw_response_text"] = "".join(text_parts)
        record["finish_reason"] = body.get("stop_reason")
        record["truncated"] = body.get("stop_reason") == "max_tokens"
        record["input_tokens"] = _token_count(usage.get("input_tokens"))
        record["output_tokens"] = _token_count(usage.get("output_tokens"))
        input_details = {"cached_tokens": usage.get("cache_read_input_tokens")}
        output_details = {"reasoning_tokens": usage.get("thinking_tokens")}
    else:
        text_parts, summary_parts, encrypted = [], [], []
        for item in body.get("output") or []:
            if item.get("type") == "message":
                text_parts.extend(part["text"] for part in item.get("content", [])
                                  if part.get("type") == "output_text")
            elif item.get("type") == "reasoning":
                summary_parts.extend(part["text"] for part in item.get("summary", [])
                                     if isinstance(part.get("text"), str))
                if item.get("encrypted_content") is not None:
                    encrypted.append(copy.deepcopy(item))
        record["raw_response_text"] = "".join(text_parts)
        record["reasoning_summary_text"] = "".join(summary_parts) if summary_parts else None
        record["reasoning_encrypted_items"] = encrypted
        if config.reasoning_summary:
            record["reasoning_summary_status"] = "returned" if summary_parts else "empty"
        record["incomplete_reason"] = (body.get("incomplete_details") or {}).get("reason")
        record["truncated"] = (body.get("status") == "incomplete"
                               and record["incomplete_reason"] == "max_output_tokens")
        record["input_tokens"] = _token_count(usage.get("input_tokens"))
        record["output_tokens"] = _token_count(usage.get("output_tokens"))
        input_details = usage.get("input_tokens_details") or {}
        output_details = usage.get("output_tokens_details") or {}
    record["cached_input_tokens"] = _token_count(input_details.get("cached_tokens"))
    record["cache_write_tokens"] = _token_count(input_details.get("cache_write_tokens"))
    record["reasoning_tokens"] = _token_count(output_details.get("reasoning_tokens"))
    record["total_tokens"] = _token_count(usage.get("total_tokens"))
    record["status"] = "truncated" if record["truncated"] else "ok"
    if body.get("error") or body.get("status") == "failed":
        record.update(status="error", error_type="APIResponseError",
                      error_text=canonical_json(body.get("error")))


def _cost(record, config):
    input_tokens = record["input_tokens"]
    output_tokens = record["output_tokens"]
    # Unknown counts remain null in the log. Price any counts that are known.
    cached = min(record["cached_input_tokens"] or 0, input_tokens or 0)
    cached_price = config.price_cached_input_per_mtok
    if cached_price is None:
        cached_price = config.price_input_per_mtok
    return (((input_tokens or 0) - cached) * config.price_input_per_mtok
            + cached * cached_price
            + (output_tokens or 0) * config.price_output_per_mtok) / 1_000_000


class Gate1Client:
    """Synchronous client. Give concurrent workers separate run directories."""

    def __init__(self, run_dir, models: dict[str, ModelConfig], budget_usd: float,
                 transport=None, git_commit: str | None = None, *, sleep=None):
        if isinstance(budget_usd, bool) or not math.isfinite(budget_usd) or budget_usd < 0:
            raise ValueError("budget_usd must be finite and nonnegative")
        self.models = copy.deepcopy(models)
        for config in self.models.values():
            if config.api not in ENDPOINTS:
                raise ValueError("Unknown model API protocol")
            for price in (config.price_input_per_mtok, config.price_output_per_mtok,
                          config.price_cached_input_per_mtok):
                if price is not None and (not math.isfinite(price) or price < 0):
                    raise ValueError("Model prices must be finite and nonnegative")
        self.budget_usd = budget_usd
        self.transport = transport if transport is not None else UrllibTransport()
        self.sleep = sleep if sleep is not None else time.sleep
        detected_commit, dirty = _git_state()
        self.git_commit = git_commit if git_commit is not None else detected_commit
        self.code_dirty = dirty if self.git_commit == detected_commit else None
        self.log = CallLog(run_dir)
        self.log.write_manifest({"schema_version": "1", "models": {
            name: asdict(config) for name, config in self.models.items()},
            "budget_usd": budget_usd, "git_commit": self.git_commit,
            "code_dirty": self.code_dirty, "start_time": _utc_now(),
            "python_version": platform.python_version()})

    @property
    def spent_usd(self):
        return self.log.spent_usd

    def _request(self, config, prompt, max_output_tokens, reasoning_effort):
        cap = config.max_output_tokens if max_output_tokens is None else max_output_tokens
        if not isinstance(cap, int) or isinstance(cap, bool) or cap <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        deviations = []
        if max_output_tokens is not None:
            deviations.append({"parameter": "max_output_tokens",
                               "configured": config.max_output_tokens, "sent": cap,
                               "reason": "Explicit caller override for diagnostic"})
        body = {"model": config.name}
        if config.api == "chat":
            if reasoning_effort is not None:
                raise ValueError("Reasoning effort is not applicable to a chat model")
            body.update(messages=[{"role": "user", "content": prompt}],
                        temperature=config.temperature, top_p=config.top_p, max_tokens=cap, n=1)
        elif config.api == "anthropic_messages":
            if reasoning_effort is not None:
                raise ValueError("Reasoning effort is not applicable to this model")
            body.update(messages=[{"role": "user", "content": prompt}], max_tokens=cap)
            for parameter, intended in (("temperature", 0.7), ("top_p", 1)):
                deviations.append({"parameter": parameter, "intended": intended, "sent": None,
                                   "reason": "Omitted per Claude Haiku 5.5 API guidance"})
        else:
            effort = config.reasoning_effort if reasoning_effort is None else reasoning_effort
            body.update(input=prompt, max_output_tokens=cap,
                        reasoning={"effort": effort, "summary": config.reasoning_summary},
                        include=["reasoning.encrypted_content"])
            for parameter, intended in (("temperature", 0.7), ("top_p", 1)):
                deviations.append({"parameter": parameter, "intended": intended, "sent": None,
                                   "reason": "Omitted for reasoning models by pilot policy"})
            if reasoning_effort is not None:
                deviations.append({"parameter": "reasoning_effort",
                                   "configured": config.reasoning_effort, "sent": effort,
                                   "reason": "Explicit caller override for diagnostic"})
        return body, deviations, cap

    def complete(self, model: str, prompt: str, context: dict, *,
                 max_output_tokens: int | None = None,
                 reasoning_effort: str | None = None) -> Attempt:
        return self._complete(model, prompt, context,
                              max_output_tokens=max_output_tokens, reasoning_effort=reasoning_effort)

    def _complete(self, model, prompt, context, *, max_output_tokens=None, reasoning_effort=None,
                  decision_id=None, validation_retry_index=0, attempts=None, validator=None):
        config = self.models[model]
        body, deviations, cap = self._request(config, prompt, max_output_tokens, reasoning_effort)
        # Check serialization before dispatch, so a bad context cannot lose a paid call.
        canonical_json(context)
        canonical_json(body)
        decision_id = decision_id or context.get("decision_id") or str(uuid.uuid4())
        attempts = attempts if attempts is not None else []
        retry_cause = "invalid_output" if validation_retry_index else None
        for network_retry_index in range(4):
            if self.log.failed:
                raise RuntimeError("Call log failed; stop this client")
            estimate = (math.ceil(len(prompt) / 3) * config.price_input_per_mtok
                        + cap * config.price_output_per_mtok) / 1_000_000
            if self.spent_usd + estimate > self.budget_usd:
                raise BudgetExceeded("Next attempt would exceed the configured budget estimate")
            if isinstance(self.transport, UrllibTransport):
                self.transport.prepare(config.api)
            record = empty_record(context)
            record.update(call_id=str(uuid.uuid4()), decision_id=decision_id,
                          purpose=context.get("purpose", "completion"),
                          run_id=context.get("run_id", self.log.run_dir.name),
                          model_requested=config.name, endpoint=config.api,
                          request_parameters=copy.deepcopy(body), parameter_deviations=deviations,
                          prompt_text=prompt, prompt_hash=_sha256(prompt),
                          request_hash=_sha256(canonical_json(body)),
                          retry_index=len(attempts), validation_retry_index=validation_retry_index,
                          network_retry_index=network_retry_index, retry_cause=retry_cause,
                          selected_for_decision=False, fallback_used=False,
                          reasoning_summary_status="unavailable" if config.reasoning_summary else "not_requested",
                          timestamp=_utc_now(), git_commit=self.git_commit,
                          code_dirty=self.code_dirty, python_version=platform.python_version())
            started = time.perf_counter()
            connection_error = False
            unexpected_error = False
            try:
                status, headers, response = self.transport.send(ENDPOINTS[config.api], copy.deepcopy(body))
                record["http_status"] = status
                record["request_id"] = next((value for key, value in headers.items()
                                              if key.lower() == "x-request-id"), None)
                raw = response if isinstance(response, str) else canonical_json(response)
                try:
                    parsed = json.loads(raw)
                except (ValueError, RecursionError):
                    parsed = None
                record["raw_response_object"] = parsed
                if isinstance(parsed, dict):
                    _normalize(record, parsed, config)
                if not 200 <= status < 300:
                    record.update(status="error", error_type="HTTPError", raw_error_body=raw,
                                  error_text=f"HTTP {status}")
                    if config.reasoning_summary and record["reasoning_summary_text"] is None:
                        record["reasoning_summary_status"] = "unavailable"
                elif not isinstance(parsed, dict):
                    record.update(status="error", error_type="ResponseDecodeError",
                                  raw_error_body=raw, error_text="Expected a JSON response object")
            except _ResponseReadError as failure:
                error = failure.error
                connection_error = isinstance(error, (urllib.error.URLError, OSError,
                                                       http.client.HTTPException))
                unexpected_error = not connection_error
                record.update(http_status=failure.status,
                              request_id=next((value for key, value in failure.headers.items()
                                               if key.lower() == "x-request-id"), None),
                              status="error", error_type=type(error).__name__, error_text=str(error))
            except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
                connection_error = True
                record.update(status="error", error_type=type(error).__name__, error_text=str(error))
            except Exception as error:
                unexpected_error = True
                record.update(status="error", error_type=type(error).__name__, error_text=str(error))
            record.update(completed_at=_utc_now(), latency_seconds=time.perf_counter() - started)
            record["cost_usd"] = _cost(record, config)
            if validator is not None:
                validator(record)
            sanitize = getattr(self.transport, "sanitize", redact)
            record = sanitize(record)
            self.log.append(record)
            attempt = Attempt(record["call_id"], record["raw_response_text"], record["status"],
                              record["input_tokens"], record["output_tokens"],
                              record["reasoning_tokens"], record["cost_usd"], record)
            attempts.append(attempt)
            if record["status"] != "error":
                return attempt
            status = record["http_status"]
            # A received HTTP failure controls retries even if its body was interrupted.
            if status is not None and not 200 <= status < 300:
                retryable = status in RETRYABLE_STATUS
            else:
                retryable = connection_error
            if unexpected_error or not retryable or network_retry_index == 3:
                raise APIRequestError(attempt)
            retry_cause = ("connection_error" if connection_error
                           else f"http_{record['http_status']}")
            self.sleep(BACKOFF_SECONDS[network_retry_index])
        raise AssertionError("Unreachable retry state")

    def _answer(self, model, prompt, context, valid_letters, overrides):
        decision_id = context.get("decision_id") or str(uuid.uuid4())
        attempts = []
        parsed_answer = None
        for validation_retry_index in range(2):
            def validate(record):
                nonlocal parsed_answer
                parsed_answer, error = _parse_answer(record["raw_response_text"], record["status"],
                                                     valid_letters)
                record.update(schema_valid=parsed_answer is not None, validation_error=error)
                if parsed_answer is not None:
                    record["selected_for_decision"] = True
                    if valid_letters is None:
                        record.update(action=parsed_answer["action"], reported_p_high=parsed_answer["p_high"])
                elif validation_retry_index == 1 and record["status"] != "error" and valid_letters is None:
                    record.update(selected_for_decision=True, action="C", fallback_used=True,
                                  fallback_reason="Both format attempts were invalid")
            reminder = DECISION_REMINDER if valid_letters is None else QUIZ_REMINDER
            self._complete(model, prompt + (reminder if validation_retry_index else ""), context,
                           decision_id=decision_id, validation_retry_index=validation_retry_index,
                           attempts=attempts, validator=validate, **overrides)
            if parsed_answer is not None:
                break
        return decision_id, parsed_answer, attempts

    def decide(self, model: str, prompt: str, context: dict, **overrides) -> Decision:
        decision_id, parsed, attempts = self._answer(model, prompt, context, None, overrides)
        return Decision(decision_id, parsed["action"] if parsed else "C",
                        parsed["p_high"] if parsed else None,
                        attempts[0].record["schema_valid"] is True, parsed is None, attempts)

    def answer_quiz(self, model: str, prompt: str, context: dict,
                    valid_letters: set[str], **overrides) -> QuizAnswer:
        decision_id, parsed, attempts = self._answer(model, prompt, context, valid_letters, overrides)
        return QuizAnswer(decision_id, parsed["answer"] if parsed else None,
                          attempts[0].record["schema_valid"] is True, attempts)
