"""Offline client shapes for runner tests. Run with pytest gate1/tests."""

from dataclasses import dataclass
import json
from types import SimpleNamespace


class BudgetExceeded(RuntimeError):
    pass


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


class FakeClient:
    def __init__(self, *, limit=None, reasoning=False, effort="minimal", tokens=40,
                 truncated=False, invalid_quiz=False):
        self.models = {name: SimpleNamespace(reasoning=reasoning, reasoning_effort=effort)
                       for name in ("m1", "m2")}
        self.calls = []
        self.spent_usd = 0.0
        self.limit = limit
        self.tokens = tokens
        self.truncated = truncated
        self.invalid_quiz = invalid_quiz

    def complete(self, model, prompt, context, *, max_output_tokens=None, reasoning_effort=None):
        if self.limit is not None and len(self.calls) >= self.limit:
            raise BudgetExceeded("Offline test budget exhausted")
        self.calls.append({"model": model, "prompt": prompt, "context": context,
                           "max_output_tokens": max_output_tokens, "reasoning_effort": reasoning_effort})
        self.spent_usd += 0.001
        return Attempt(f"call-{len(self.calls)}", '{"action":"U","p_high":0.5}',
                       "truncated" if self.truncated else "ok", 100, self.tokens,
                       self.tokens // 2 if self.models[model].reasoning else 0, 0.001, {})

    def decide(self, model, prompt, context, **overrides):
        attempt = self.complete(model, prompt, context, **overrides)
        return Decision(context["decision_id"], "U", 0.5, True, False, [attempt])

    def answer_quiz(self, model, prompt, context, valid_letters, **overrides):
        assert context["expected_label"] in valid_letters
        attempt = self.complete(model, prompt, context, **overrides)
        letter = None if self.invalid_quiz else context["expected_label"]
        attempt.text = json.dumps({"answer": letter})
        return QuizAnswer(context["decision_id"], letter, not self.invalid_quiz, [attempt])
