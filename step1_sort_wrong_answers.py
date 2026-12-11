"""Step 1: sort wrong comprehension answers into three error types.

Covers both comprehension banks and both models:
  bank 1: stage2/<model>.json        (options fixed in stage2/bank.json)
  bank 2: stage3/bank2_<model>.json  (options shuffled per call; each call
                                      records its own option_order)

Error types, applied in this order to each wrong answer:
  wrong_format      the reply is not a valid option letter, or it gives the
                    correct VALUE instead of the letter
  arithmetic_slip   the reply is an option whose whole-number value is
                    within the slip tolerance of the correct whole number
  wrong_rule        any other wrong option

These are mechanical first-pass labels. Every wrong call is listed in the
detail CSV, so each label can be checked by hand before the table is
committed.

Usage (from the repo root):
  python3 step1_sort_wrong_answers.py
  python3 step1_sort_wrong_answers.py --slip-tolerance 1
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

SKILLS = ["action", "harm", "score", "fines"]
TYPES = ["arithmetic_slip", "wrong_rule", "wrong_format"]
MODELS = ["gpt-4.1-mini-2025-04-14", "gpt-4.1-2025-04-14"]
BANK1_BANK = Path("stage2/bank.json")

# (bank label, path to a model's result file, where the options come from)
SOURCES = [
    ("bank1", lambda m: Path(f"stage2/{m}.json"), "fixed"),
    ("bank2", lambda m: Path(f"stage3/bank2_{m}.json"), "per_call"),
]


def first_number(text):
    """First number in a string, or None. Commas are ignored."""
    if text is None:
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", str(text).replace(",", ""))
    return float(m.group()) if m else None


def classify(options, correct_letter, raw_response, parsed_answer, tolerance):
    """Return (label, chosen_value) for one wrong answer.

    options: dict letter -> option text, as shown to the model on this call.
    """
    correct_value = first_number(options.get(correct_letter))

    # 1. Wrong format: no valid letter, or the correct value given instead.
    if parsed_answer not in options:
        return "wrong_format", None
    chosen_value = first_number(options[parsed_answer])
    value_in_raw = first_number(raw_response)
    if (
        value_in_raw is not None
        and correct_value is not None
        and value_in_raw == correct_value
        and parsed_answer != correct_letter
        and not re.search(r'"answer"\s*:\s*"[ABC]"', str(raw_response))
    ):
        return "wrong_format", chosen_value

    # 2. Arithmetic slip: a near miss between two whole numbers.
    #    Fractions are never slips (0.9 vs 0.3 is a tripled count, a rule error).
    if (
        chosen_value is not None
        and correct_value is not None
        and chosen_value.is_integer()
        and correct_value.is_integer()
        and abs(chosen_value - correct_value) <= tolerance
    ):
        return "arithmetic_slip", chosen_value

    # 3. Otherwise a wrong option: a misread rule.
    return "wrong_rule", chosen_value


def bank1_options():
    with BANK1_BANK.open(encoding="utf-8") as f:
        bank = json.load(f)
    return {q["id"]: q["options"] for q in bank["questions"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("step1_output"))
    parser.add_argument("--slip-tolerance", type=float, default=1.0)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fixed_options = bank1_options()
    details = []
    counts = {}
    totals = Counter()
    correct = Counter()
    missing = []

    for bank_label, path_for, option_source in SOURCES:
        for model in MODELS:
            path = path_for(model)
            if not path.exists():
                missing.append(str(path))
                continue
            with path.open(encoding="utf-8") as f:
                record = json.load(f)
            for call in record["parts"]["comprehension"]:
                key = (bank_label, model, call["skill"])
                totals[key] += 1
                if call["correct"]:
                    correct[key] += 1
                    continue

                if option_source == "fixed":
                    options = fixed_options[call["id"]]
                else:
                    options = call["option_order"]

                label, chosen = classify(
                    options, call["expected"], call["raw_response"],
                    call["answer"], args.slip_tolerance,
                )
                counts.setdefault(key, Counter())[label] += 1
                details.append({
                    "bank": bank_label,
                    "model": model,
                    "skill": call["skill"],
                    "question_id": call["id"],
                    "rep": call["rep"],
                    "options_shown": "; ".join(f"{k}={v}" for k, v in options.items()),
                    "raw_response": call["raw_response"],
                    "parsed_answer": call["answer"],
                    "correct_letter": call["expected"],
                    "correct_value": options.get(call["expected"], ""),
                    "chosen_value": "" if chosen is None else chosen,
                    "error_type": label,
                })

    if missing:
        print("WARNING: these result files were not found and were skipped:")
        for m in missing:
            print("  ", m)
        print()

    table_path = args.out_dir / "wrong_answer_table.csv"
    fields = ["bank", "model", "skill", "total", "correct", "wrong",
              "arithmetic_slip", "wrong_rule", "wrong_format"]
    with table_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for bank_label, _, _ in SOURCES:
            for model in MODELS:
                if not any(k[0] == bank_label and k[1] == model for k in totals):
                    continue
                model_sum = Counter()
                for skill in SKILLS:
                    key = (bank_label, model, skill)
                    c = counts.get(key, Counter())
                    row = {
                        "bank": bank_label, "model": model, "skill": skill,
                        "total": totals[key], "correct": correct[key],
                        "wrong": totals[key] - correct[key],
                        **{t: c[t] for t in TYPES},
                    }
                    writer.writerow(row)
                    model_sum.update({k: v for k, v in row.items()
                                      if k not in ("bank", "model", "skill")})
                writer.writerow({"bank": bank_label, "model": model,
                                 "skill": "ALL", **dict(model_sum)})

    details_path = args.out_dir / "wrong_answer_details.csv"
    if details:
        with details_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(details[0].keys()))
            writer.writeheader()
            writer.writerows(details)

    print(f"Wrote {table_path}")
    print(f"Wrote {details_path} ({len(details)} wrong calls)")
    print(f"Slip tolerance: {args.slip_tolerance}\n")
    print(table_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()