"""Check quiz labels, audit and resume. Run with pytest gate1/tests/test_comprehension.py."""

import json

import pytest

from gate1.comprehension import (
    build_quiz_prompt, check_answerability, load_questions, run_comprehension, shuffled_options,
)
from gate1.states import rules_text
from gate1.strategy_signal import read_rows
from gate1.tests.fakes_runner import BudgetExceeded, FakeClient



# The frozen default is the v3 bank; these tests check behaviour on the v2 bank by name.
BANK2 = __import__("pathlib").Path(__file__).resolve().parents[2] / "stage3" / "bank2.json"

def test_numeric_labels_and_expected_answer_after_deterministic_shuffle():
    question = next(q for q in load_questions(BANK2) if q["id"] == "a4")
    seen = set()
    for rep in range(12):
        options, expected = shuffled_options("m1", question, rep)
        assert (options, expected) == shuffled_options("m1", question, rep)
        assert options[int(expected) - 1] == "O"
        seen.add(expected)
        prompt = build_quiz_prompt(question, options)
        assert prompt.startswith(rules_text())
        assert prompt.endswith('Output ONLY JSON in this format, replacing the placeholder: {"answer":"<1, 2 or 3>"}')
        assert all(f"{i}. " in prompt for i in range(1, 4))
    assert seen == {"1", "2", "3"}


def test_option_count_changes_placeholder():
    assert build_quiz_prompt({"stem": "Pick."}, ["x", "y"]).endswith('{"answer":"<1 or 2>"}')
    assert build_quiz_prompt({"stem": "Pick."}, ["w", "x", "y", "z"]).endswith('{"answer":"<1, 2, 3 or 4>"}')


def test_answerability_accepts_new_public_field_definition():
    report = check_answerability(load_questions(BANK2))
    assert report["checked"] == 40
    assert report["questions_relying_on_unstated_facts"] == []


def test_quiz_resume_and_answerability_written_without_silent_exclusion(tmp_path):
    client = FakeClient(limit=7)
    status = run_comprehension(client, tmp_path, ["m1"], bank_path=BANK2, budget_exception=BudgetExceeded)
    assert status == {"planned": 40, "done": 7, "stopped_reason": "budget_exceeded"}
    original_ids = set(read_rows(tmp_path / "comprehension.jsonl"))
    resumed = FakeClient()
    status = run_comprehension(resumed, tmp_path, ["m1"], bank_path=BANK2, budget_exception=BudgetExceeded)
    assert len(resumed.calls) == 33 and status["done"] == 40
    assert not (original_ids & {call["context"]["decision_id"] for call in resumed.calls})
    rows = list(read_rows(tmp_path / "comprehension.jsonl").values())
    assert all(row["correct"] is True and row["valid_first"] is True for row in rows)
    assert any(row["question_id"] == "a10" for row in rows)
    assert all(row["tokens"]["output_tokens"] == 40 for row in rows)
    audit = json.loads((tmp_path / "quiz_answerability.json").read_text())
    assert audit["checked"] == 40 and audit["excluded_question_ids"] == []


def test_explicit_exclusion_and_invalid_answer(tmp_path):
    status = run_comprehension(FakeClient(invalid_quiz=True), tmp_path, ["m1"], exclude=["a10"], bank_path=BANK2,
                               budget_exception=BudgetExceeded)
    assert status["planned"] == status["done"] == 39
    rows = read_rows(tmp_path / "comprehension.jsonl").values()
    assert all(row["question_id"] != "a10" and row["correct"] is None for row in rows)
    audit = json.loads((tmp_path / "quiz_answerability.json").read_text())
    assert audit["excluded_question_ids"] == ["a10"]


def test_unknown_exclusion_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown excluded"):
        run_comprehension(FakeClient(), tmp_path, ["m1"], exclude=["typo"], bank_path=BANK2, budget_exception=BudgetExceeded)
