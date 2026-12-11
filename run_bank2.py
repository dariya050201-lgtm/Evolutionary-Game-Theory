"""(4) Run the fresh Stage-3 bank against both pinned snapshots.

40 new questions (stage3/bank2.json) x 3 reps x 2 models = 240 calls.
Option order is shuffled on EVERY call (deterministic per-call seed), so
each (model, question, rep) gets its own A/B/C layout; the expected
letter is recomputed per call from the correct value. Frozen settings
(temperature 0.7, top_p 1.0, max_tokens 64, tools []) are enforced from
metrics_definitions.FROZEN_CONSTANTS. Rules text = the clarified draft
(stage3/rules_clarified.txt). NOT a gate: results are diagnostic /
pre-gate and are written under stage3/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import metrics_definitions
from model_screening import (
    cost_for_tokens,
    load_local_env,
    load_pricing,
    parse_answer,
    parse_json_object,
    safe_filename,
)

API_URL = "https://api.openai.com/v1/chat/completions"
PRICING_PATH = Path("costs/model_screening_pricing.json")
BANK_PATH = Path("stage3/bank2.json")
RULES_PATH = Path("stage3/rules_clarified.txt")
DEFAULT_MODELS = ["gpt-4.1-mini-2025-04-14", "gpt-4.1-2025-04-14"]
SKILLS = ["action", "harm", "score", "fines"]
LETTERS = ["A", "B", "C"]


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True,
            capture_output=True, text=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def load_bank(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        bank = json.load(f)
    assert bank["n_questions"] == len(bank["questions"])
    for q in bank["questions"]:
        assert len(q["options"]) == 3
        assert q["answer_value"] in q["options"]
    return bank


def api_key() -> str:
    load_local_env()
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise SystemExit(
            "OPENAI_API_KEY not set. Export it or put it in a .env file in "
            "the repo root (gitignored)."
        )
    return key


def chat_completion(
    key: str, model: str, prompt: str,
    temperature: float, top_p: float, max_tokens: int,
) -> dict:
    body = json.dumps({
        "model": model,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "tools": [],
        "tool_choice": "none",
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")
    request = urllib.request.Request(
        API_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept-Encoding": "identity",
        },
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.loads(response.read().decode("utf-8"))
    latency = time.perf_counter() - started
    choice = payload["choices"][0]
    return {
        "raw_text": choice["message"]["content"] or "",
        "latency_seconds": round(latency, 6),
        "finish_reason": choice.get("finish_reason"),
        "input_tokens": payload["usage"]["prompt_tokens"],
        "output_tokens": payload["usage"]["completion_tokens"],
        "error": None,
        "http_status": 200,
    }


def run_model(
    key: str, model: str, model_idx: int, bank: dict, rules: str, reps: int,
    pricing: dict, temperature: float, top_p: float, max_tokens: int,
) -> dict:
    rows = []
    for q in bank["questions"]:
        for rep in range(1, reps + 1):
            # per-call deterministic option shuffle
            rng = random.Random(
                f"{bank['bank_seed']}|{q['id']}|{rep}|{model_idx}"
            )
            perm = rng.sample([0, 1, 2], 3)
            mapping = {LETTERS[i]: q["options"][perm[i]]
                       for i in range(3)}
            expected = next(
                l for l, v in mapping.items() if v == q["answer_value"]
            )
            parts = [f"{l}: {mapping[l]}" for l in LETTERS]
            question_text = q["stem"] + " " + " ".join(parts)
            prompt = (
                f"{rules}\n\n"
                "Answer the following single question. Return only JSON "
                "in this exact format: {\"answer\":\"A\"}.\n"
                f"Question: {question_text}\n\n"
                "Use only the information provided in this prompt."
            )
            prompt_hash = hashlib.sha256(
                prompt.encode("utf-8")).hexdigest()
            try:
                call = chat_completion(
                    key, model, prompt, temperature, top_p, max_tokens
                )
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:500]
                call = {
                    "raw_text": None, "latency_seconds": None,
                    "finish_reason": None, "input_tokens": 0,
                    "output_tokens": 0,
                    "error": f"HTTP {exc.code}: {detail}",
                    "http_status": exc.code,
                }
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                call = {
                    "raw_text": None, "latency_seconds": None,
                    "finish_reason": None, "input_tokens": 0,
                    "output_tokens": 0,
                    "error": f"{type(exc).__name__}: {exc}",
                    "http_status": None,
                }
            raw = call["raw_text"]
            parsed = parse_answer(raw) if raw is not None else None
            correct = (parsed == expected) if raw is not None else False
            rows.append({
                "id": q["id"],
                "skill": q["skill"],
                "rep": rep,
                "option_order": mapping,
                "expected": expected,
                "expected_value": q["answer_value"],
                "answer": parsed,
                "correct": correct,
                "prompt_hash": prompt_hash,
                "raw_response": raw,
                "call": {
                    "latency_seconds": call["latency_seconds"],
                    "finish_reason": call["finish_reason"],
                    "input_tokens": call["input_tokens"],
                    "output_tokens": call["output_tokens"],
                    "error": call["error"],
                    "http_status": call["http_status"],
                },
            })
            status = "ok " if correct else "ERR" if call["error"] else "WRONG"
            print(
                f"  {model} {q['id']} rep{rep}: {status} "
                f"(answered {parsed!r}, expected {expected!r} "
                f"order={list(mapping.values())})",
                flush=True,
            )

    n = len(rows)
    by_skill = {s: {"correct": 0, "total": 0} for s in SKILLS}
    letter_dist = {l: 0 for l in LETTERS}
    letter_correct = {l: 0 for l in LETTERS}
    per_q = {}
    for r in rows:
        by_skill[r["skill"]]["total"] += 1
        if r["correct"]:
            by_skill[r["skill"]]["correct"] += 1
        if r["answer"] in letter_dist:
            letter_dist[r["answer"]] += 1
            if r["correct"]:
                letter_correct[r["answer"]] += 1
        pq = per_q.setdefault(r["id"], {"skill": r["skill"], "correct": 0,
                                        "total": 0,
                                        "expected_value": r["expected_value"]})
        pq["total"] += 1
        if r["correct"]:
            pq["correct"] += 1
    total_correct = sum(v["correct"] for v in by_skill.values())
    json_ok = sum(1 for r in rows if r["raw_response"] is not None
                  and parse_json_object(r["raw_response"]) is not None)
    api_errors = sum(1 for r in rows if r["call"]["error"] is not None)
    input_tokens = sum(r["call"]["input_tokens"] for r in rows)
    output_tokens = sum(r["call"]["output_tokens"] for r in rows)
    entry = pricing.get(model)
    cost = cost_for_tokens(input_tokens, output_tokens, entry) \
        if entry else None
    metrics = {
        "calls": n,
        "api_errors": api_errors,
        "json_object_rate": json_ok / n if n else None,
        "comprehension": {
            s: {
                "correct": by_skill[s]["correct"],
                "total": by_skill[s]["total"],
                "rate": (by_skill[s]["correct"] / by_skill[s]["total"]
                         if by_skill[s]["total"] else None),
            } for s in SKILLS
        },
        "comprehension_overall": {
            "correct": total_correct, "total": n,
            "rate": total_correct / n if n else None,
        },
        "chosen_letter_distribution": {
            "counts": letter_dist,
            "correct_by_letter": letter_correct,
        },
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
        "pricing_used": {
            "model": model,
            "input_per_1m": entry["input_per_1m"] if entry else None,
            "output_per_1m": entry["output_per_1m"] if entry else None,
            "source": str(PRICING_PATH),
        },
        "api_cost_usd": cost,
    }
    return {
        "record": {
            "run": "stage3_fresh_bank",
            "purpose": "diagnostic/pre-gate: mostly one-step, per-call "
                       "option shuffle, clarified rules text",
            "model": model,
            "model_snapshot": model,
            "code_commit": git_commit(),
            "bank": {
                "path": str(BANK_PATH),
                "bank_seed": bank["bank_seed"],
                "n_questions": bank["n_questions"],
                "per_skill": bank["per_skill"],
                "one_step_questions": bank.get("one_step_questions"),
                "sha256": hashlib.sha256(BANK_PATH.read_bytes()).hexdigest(),
            },
            "rules_text": {
                "path": str(RULES_PATH),
                "sha256": hashlib.sha256(RULES_PATH.read_bytes()).hexdigest(),
            },
            "frozen_settings": {
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "tools": [],
                "tool_choice": "none",
            },
            "reps_per_question": reps,
            "options_shuffled_per_call": True,
        },
        "parts": {"comprehension": rows, "per_question": per_q},
        "metrics": metrics,
    }


def write_summary_csv(records: list, out_path: Path) -> None:
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        header = ["model", "snapshot", "commit", "reps"]
        for s in SKILLS:
            header += [f"{s} correct", f"{s} total", f"{s} rate"]
        header += ["overall correct", "overall total", "overall rate",
                   "json_object_rate", "api_errors", "input_tokens",
                   "output_tokens", "total_tokens", "api_cost_usd",
                   "letter A", "letter B", "letter C"]
        writer.writerow(header)
        for rec in records:
            m = rec["metrics"]
            row = [rec["record"]["model"], rec["record"]["model_snapshot"],
                   rec["record"]["code_commit"],
                   rec["record"]["reps_per_question"]]
            for s in SKILLS:
                c = m["comprehension"][s]
                row += [c["correct"], c["total"],
                        f"{c['rate']:.4f}" if c["rate"] is not None else "n/a"]
            o = m["comprehension_overall"]
            ld = m["chosen_letter_distribution"]["counts"]
            row += [o["correct"], o["total"],
                    f"{o['rate']:.4f}" if o["rate"] is not None else "n/a",
                    f"{m['json_object_rate']:.4f}", m["api_errors"],
                    m["usage"]["input_tokens"], m["usage"]["output_tokens"],
                    m["usage"]["total_tokens"],
                    f"{m['api_cost_usd']:.4f}"
                    if m["api_cost_usd"] is not None else "pricing-missing",
                    ld["A"], ld["B"], ld["C"]]
            writer.writerow(row)


def write_per_question_csv(records: list, out_path: Path) -> None:
    mini = records[0]["parts"]["per_question"]
    full = records[1]["parts"]["per_question"]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "skill", "expected_value",
                         "mini correct", "mini total",
                         "4.1 correct", "4.1 total"])
        for qid, m in mini.items():
            g = full.get(qid, {"correct": 0, "total": 0})
            writer.writerow([qid, m["skill"], m["expected_value"],
                             m["correct"], m["total"], g["correct"],
                             g["total"]])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--bank", type=Path, default=BANK_PATH)
    parser.add_argument("--rules", type=Path, default=RULES_PATH)
    parser.add_argument("--pricing", type=Path, default=PRICING_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("stage3"))
    args = parser.parse_args()

    bank = load_bank(args.bank)
    rules = args.rules.read_text(encoding="utf-8").strip()
    pricing = load_pricing(args.pricing)
    key = api_key()
    fc = metrics_definitions.FROZEN_CONSTANTS
    for name, want in (("temperature", 0.7), ("top_p", 1.0),
                       ("output_token_limit", 64)):
        got = fc[name]["value"]
        assert got == want, (
            f"FROZEN_CONSTANTS[{name}]['value'] is {got!r}, expected {want!r}"
        )
    temperature, top_p, max_tokens = 0.7, 1.0, 64

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for idx, model in enumerate(args.models):
        print(f"\n=== {model} ===", flush=True)
        rec = run_model(
            key, model, idx, bank, rules, args.reps, pricing,
            temperature, top_p, max_tokens,
        )
        out = args.output_dir / f"bank2_{safe_filename(model)}.json"
        with out.open("w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)
            f.write("\n")
        m = rec["metrics"]
        print(f"  saved {out}: {m['comprehension_overall']['correct']}/"
              f"{m['comprehension_overall']['total']} "
              f"(${m['api_cost_usd']:.4f})", flush=True)
        records.append(rec)

    write_summary_csv(records, args.output_dir / "bank2_summary.csv")
    if len(records) == 2:
        write_per_question_csv(
            records, args.output_dir / "bank2_per_question.csv")
    total_cost = sum(r["metrics"]["api_cost_usd"] or 0.0 for r in records)
    print(f"\nTotal cost: ${total_cost:.4f}")
    print("Per-skill (correct/total) and chosen-letter distribution:")
    for rec in records:
        m = rec["metrics"]
        print(f"\n  {rec['record']['model']}  "
              f"overall {m['comprehension_overall']['correct']}/"
              f"{m['comprehension_overall']['total']}")
        for s in SKILLS:
            c = m["comprehension"][s]
            print(f"    {s:7s} {c['correct']}/{c['total']}  "
                  f"({c['rate']:.1%})")
        ld = m["chosen_letter_distribution"]
        print(f"    letters: {ld['counts']}  "
              f"correct-by-letter: {ld['correct_by_letter']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
