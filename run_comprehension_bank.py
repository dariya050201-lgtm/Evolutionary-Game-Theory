"""Run the Stage 2 comprehension bank against OpenAI chat models.

Frozen sampling (metrics_definitions.FROZEN_CONSTANTS, unchanged from Stage 1):
temperature 0.7, top_p 1.0, max_tokens 64. Text-only: tools=[],
tool_choice="none". Each bank question is asked --reps times (default 3) per
model.

Model snapshots are PINNED by date (Phase 2 requirement); defaults:
    gpt-4.1-mini-2025-04-14
    gpt-4.1-2025-04-14
(the gpt-4.1 family's release-date snapshots; the base names are aliases
that can move, so we pin the dated ids). Pass --models to override. The
pinned snapshot id is recorded in every run record (Stage 1 records were
"latest"; those are left untouched).

Transport: stdlib urllib chat-completions client with Accept-Encoding:
identity — the same convention as stage1_feasibility.py / model_client.py
(identity keeps responses text-only). No API key is ever written to output.
Key source: OPENAI_API_KEY environment variable or a .env file in the
current directory (gitignored), via model_screening.load_local_env().

Grading is the frozen Stage 1 parser (model_screening.parse_answer): the
model must return JSON {"answer":"A"} with A/B/C matching an option letter.

Outputs (default directory stage2/, Stage 1 files untouched):
    <model>.json                     full per-call records + metrics + cost
    bank_comprehension_summary.csv   per-model per-skill rows + cost

Usage:
    python3 run_comprehension_bank.py
    python3 run_comprehension_bank.py --models gpt-4.1-2025-08-05 --reps 3
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import metrics_definitions
import model_screening
from model_screening import (
    cost_for_tokens,
    load_local_env,
    load_pricing,
    parse_answer,
    parse_json_object,
    safe_filename,
    understanding_prompt,
)

API_URL = "https://api.openai.com/v1/chat/completions"
PRICING_PATH = Path("costs/model_screening_pricing.json")
BANK_PATH = Path("stage2/bank.json")
DEFAULT_MODELS = ["gpt-4.1-mini-2025-04-14", "gpt-4.1-2025-04-14"]
SKILLS = ["action", "harm", "score", "fines"]


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True,
            text=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def load_bank(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        bank = json.load(f)
    for q in bank["questions"]:
        expected_hash = hashlib.sha256(
            understanding_prompt(q["question"]).encode("utf-8")
        ).hexdigest()
        if expected_hash != q["prompt_hash"]:
            raise SystemExit(
                f"bank prompt hash mismatch for {q['id']}: the prompt text no "
                "longer matches the frozen bank. Rebuild with "
                "comprehension_bank.py."
            )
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
    """One frozen-settings text-only chat completion call."""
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
    key: str, model: str, bank: dict, reps: int, pricing: dict,
    temperature: float, top_p: float, max_tokens: int,
) -> dict:
    """All reps of all questions for one model, in bank order."""
    rows = []
    for q in bank["questions"]:
        prompt = understanding_prompt(q["question"])
        for rep in range(1, reps + 1):
            try:
                call = chat_completion(
                    key, model, prompt, temperature, top_p, max_tokens
                )
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:500]
                call = {
                    "raw_text": None, "latency_seconds": None,
                    "finish_reason": None, "input_tokens": 0,
                    "output_tokens": 0, "error": f"HTTP {exc.code}: {detail}",
                    "http_status": exc.code,
                }
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                call = {
                    "raw_text": None, "latency_seconds": None,
                    "finish_reason": None, "input_tokens": 0,
                    "output_tokens": 0, "error": f"{type(exc).__name__}: {exc}",
                    "http_status": None,
                }
            raw = call["raw_text"]
            parsed_obj = parse_json_object(raw) if raw is not None else None
            parsed_answer = parse_answer(raw) if raw is not None else None
            correct = (
                parsed_answer == q["answer"] if raw is not None else False
            )
            rows.append({
                "id": q["id"],
                "skill": q["skill"],
                "rep": rep,
                "prompt_hash": q["prompt_hash"],
                "expected": q["answer"],
                "answer": parsed_answer,
                "correct": correct,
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
                f"(answered {parsed_answer!r}, expected {q['answer']!r})"
            )

    n = len(rows)
    by_skill: dict[str, dict[str, int]] = {
        s: {"correct": 0, "total": 0} for s in SKILLS
    }
    for r in rows:
        by_skill[r["skill"]]["total"] += 1
        if r["correct"]:
            by_skill[r["skill"]]["correct"] += 1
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
        "json_object_rate": json_ok / n,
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
            "run": "stage2_comprehension_bank",
            "model": model,
            "model_snapshot": model,  # pinned dated snapshot id
            "code_commit": git_commit(),
            "bank": {
                "path": str(BANK_PATH),
                "bank_seed": bank["bank_seed"],
                "n_questions": bank["n_questions"],
                "per_skill": bank["per_skill"],
                "sha256": hashlib.sha256(
                    BANK_PATH.read_bytes()
                ).hexdigest(),
            },
            "frozen_settings": {
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "tools": [],
                "tool_choice": "none",
            },
            "reps_per_question": reps,
            "prompt_format": bank["prompt_format"],
        },
        "parts": {"comprehension": rows},
        "metrics": metrics,
    }


def write_summary_csv(records: list[dict], out_path: Path) -> None:
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        header = ["model", "snapshot", "commit", "reps"]
        for s in SKILLS:
            header += [f"{s} correct", f"{s} total", f"{s} rate"]
        header += [
            "overall correct", "overall total", "overall rate",
            "json_object_rate", "api_errors", "input_tokens",
            "output_tokens", "total_tokens", "api_cost_usd",
        ]
        writer.writerow(header)
        for rec in records:
            m = rec["metrics"]
            row = [
                rec["record"]["model"], rec["record"]["model_snapshot"],
                rec["record"]["code_commit"],
                rec["record"]["reps_per_question"],
            ]
            for s in SKILLS:
                c = m["comprehension"][s]
                row += [
                    c["correct"], c["total"],
                    f"{c['rate']:.4f}" if c["rate"] is not None else "n/a",
                ]
            o = m["comprehension_overall"]
            row += [
                o["correct"], o["total"],
                f"{o['rate']:.4f}" if o["rate"] is not None else "n/a",
                f"{m['json_object_rate']:.4f}", m["api_errors"],
                m["usage"]["input_tokens"], m["usage"]["output_tokens"],
                m["usage"]["total_tokens"],
                f"{m['api_cost_usd']:.4f}" if m["api_cost_usd"] is not None
                else "pricing-missing",
            ]
            writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                        help="Pinned dated snapshot ids (default: %(default)s)")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--bank", type=Path, default=BANK_PATH)
    parser.add_argument("--pricing", type=Path, default=PRICING_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("stage2"))
    args = parser.parse_args()

    bank = load_bank(args.bank)
    pricing = load_pricing(args.pricing)
    key = api_key()
    fc = metrics_definitions.FROZEN_CONSTANTS
    # Frozen protocol guard: reject the run before any API spend if the
    # frozen constants are not the exact scalar values.
    for name, want in (("temperature", 0.7), ("top_p", 1.0),
                       ("output_token_limit", 64)):
        got = fc[name]["value"]
        assert got == want, (
            f"FROZEN_CONSTANTS[{name}]['value'] is {got!r}, expected {want!r}"
        )
    missing = [m for m in args.models if m not in pricing]
    if missing:
        print(f"WARNING: no pricing for {missing}; cost will be recorded as "
              "null ('pricing-missing' in the CSV).", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for model in args.models:
        print(f"\n=== {model} ({len(bank['questions'])} questions x "
              f"{args.reps} reps) ===", flush=True)
        started = time.time()
        rec = run_model(
            key, model, bank, args.reps, pricing,
            fc["temperature"]["value"], fc["top_p"]["value"],
            fc["output_token_limit"]["value"],
        )
        rec["record"]["runtime_seconds"] = round(time.time() - started, 3)
        out_path = args.output_dir / f"{safe_filename(model)}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)
            f.write("\n")
        m = rec["metrics"]
        print(f"  saved {out_path}")
        if m["api_cost_usd"] is not None:
            print(f"  overall {m['comprehension_overall']['correct']}/"
                  f"{m['comprehension_overall']['total']} "
                  f"({m['comprehension_overall']['rate']:.1%}), "
                  f"json_object_rate {m['json_object_rate']:.1%}, "
                  f"cost ${m['api_cost_usd']:.4f}")
        else:
            print(f"  overall {m['comprehension_overall']['correct']}/"
                  f"{m['comprehension_overall']['total']}, "
                  f"cost: pricing missing")
        records.append(rec)

    summary = args.output_dir / "bank_comprehension_summary.csv"
    write_summary_csv(records, summary)
    print(f"\nSummary: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
