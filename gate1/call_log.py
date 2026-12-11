"""Persist complete HTTP attempts; import CallLog from the Gate 1 client."""

import copy
import json
import math
import os
import re
import threading
from pathlib import Path


SCHEMA_KEYS = frozenset("""
schema_version call_id decision_id purpose run_id parent_id branch_id arm
reproduction_mode seed_block round agent_slot strategy_id strategy_text_hash
strategy_parent_id state_id sample_index question_id supplied_history
supplied_history_text prompt_text prompt_hash request_hash prompt_template_version
model_requested model_snapshot_returned endpoint request_parameters
parameter_deviations request_id response_id http_status raw_response_object
raw_response_text raw_error_body reasoning_summary_text reasoning_summary_status
reasoning_encrypted_items input_tokens output_tokens cached_input_tokens
cache_write_tokens reasoning_tokens total_tokens finish_reason status
incomplete_reason truncated error_type error_text retry_index validation_retry_index
network_retry_index retry_cause schema_valid validation_error selected_for_decision
action reported_p_high fallback_used fallback_reason audit_performed
violation_detected fine_issued fine_amount score harm_count public_round_record
outcome_status timestamp completed_at latency_seconds git_commit code_dirty
sdk_version python_version context cost_usd null_reasons
""".split())

CONTEXT_KEYS = frozenset("""
purpose run_id parent_id branch_id arm reproduction_mode seed_block round agent_slot
strategy_id strategy_text_hash strategy_parent_id state_id sample_index question_id
supplied_history supplied_history_text prompt_template_version
""".split())


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def empty_record(context):
    record = dict.fromkeys(SCHEMA_KEYS)
    record.update({key: copy.deepcopy(context[key]) for key in CONTEXT_KEYS
                   if key in context})
    record.update(schema_version="1", context=copy.deepcopy(context),
                  parameter_deviations=[], reasoning_encrypted_items=[],
                  null_reasons={}, cost_usd=0.0, outcome_status="not_applicable")
    return record


def explain_nulls(record):
    """Explain each unavailable top-level field without inventing values."""
    previous = record.get("null_reasons", {})
    reasons = {}
    for key, value in record.items():
        if value is not None:
            continue
        if key in previous:
            reasons[key] = previous[key]
        elif key in CONTEXT_KEYS:
            reasons[key] = "Not supplied by the caller."
        elif key.endswith("tokens"):
            reasons[key] = "Not reported by the API; usage is unknown."
        elif key in {"git_commit", "code_dirty"}:
            reasons[key] = "Source state could not be determined."
        elif key == "sdk_version":
            reasons[key] = "Uses standard-library urllib, not an SDK."
        elif key in {"schema_valid", "validation_error"}:
            reasons[key] = "Validation was not requested or no validation error occurred."
        else:
            reasons[key] = "Unavailable or not applicable to this attempt."
    record["null_reasons"] = reasons


def redact(value, secrets=()):
    """Remove credentials if a server echoes them in an error or response."""
    if isinstance(value, str):
        # Error bodies can contain serialized JSON as well as ordinary text.
        if value.lstrip().startswith(("{", "[")):
            try:
                parsed = json.loads(value)
            except (ValueError, RecursionError):
                parsed = None
            if isinstance(parsed, (dict, list)):
                sanitized = redact(parsed, secrets)
                if sanitized != parsed:
                    return canonical_json(sanitized)
        for secret in secrets:
            if secret:
                value = value.replace(secret, "[REDACTED]")
        value = re.sub(r"\bsk-[A-Za-z0-9_-]+", "[REDACTED]", value)
        value = re.sub(r"(?i)\bBearer\s+[^\s\"'<>]+", "Bearer [REDACTED]", value)
        return re.sub(r"(?im)\b(authorization|proxy-authorization|cookie|set-cookie|"
                      r"openai_api_key|api_key|x-api-key)\s*[:=]\s*[^\r\n]+",
                      r"\1: [REDACTED]", value)
    if isinstance(value, list):
        return [redact(item, secrets) for item in value]
    if isinstance(value, dict):
        sensitive = {"authorization", "proxy-authorization", "cookie", "set-cookie",
                     "api_key", "openai_api_key", "x-api-key"}
        return {key: "[REDACTED]" if key.lower() in sensitive else redact(item, secrets)
                for key, item in value.items()}
    return value


class CallLog:
    """Use one client per run directory. A failed write disables further calls."""

    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "attempts.jsonl"
        self._lock = threading.RLock()
        self.failed = False
        costs = []
        if self.path.exists():
            with self.path.open(encoding="utf-8") as stream:
                for line in stream:
                    record = json.loads(line)
                    cost = record["cost_usd"]
                    if isinstance(cost, bool) or not isinstance(cost, (float, int)):
                        raise ValueError("Attempt log has invalid cost_usd")
                    if not math.isfinite(cost) or cost < 0:
                        raise ValueError("Attempt log has invalid cost_usd")
                    costs.append(cost)
        self.spent_usd = math.fsum(costs)

    def write_manifest(self, manifest):
        """Keep prior client configurations when a run resumes."""
        with self._lock:
            target = self.run_dir / "manifest.json"
            if target.exists():
                previous = json.loads(target.read_text(encoding="utf-8"))
                manifest["previous_sessions"] = previous.get("previous_sessions", []) + [
                    {key: value for key, value in previous.items() if key != "previous_sessions"}
                ]
            self._write(target, canonical_json(redact(manifest)) + "\n", "w")

    def _write(self, target, text, mode):
        if self.failed:
            raise RuntimeError("Call log failed; stop this client")
        try:
            with target.open(mode, encoding="utf-8") as stream:
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
        except BaseException:
            self.failed = True
            raise

    def append(self, record):
        with self._lock:
            explain_nulls(record)
            missing = SCHEMA_KEYS - record.keys()
            if missing:
                raise ValueError(f"Attempt record lacks keys: {sorted(missing)}")
            self._write(self.path, canonical_json(record) + "\n", "a")
            self.spent_usd = math.fsum((self.spent_usd, record["cost_usd"]))
