"""(2) Diagnostic only, NOT for the gate.

Rerun the ten reviewed questions (action_1, action_4, action_6, action_9,
action_10, harm_6, score_4, score_9, fines_5, fines_10) from the frozen
stage2 bank: 3 reps x 2 models, with brief reasoning ALLOWED
(max_tokens 512 instead of the frozen 64; temperature/top_p unchanged).

Prompt: the exact stage2 GAME_RULES + same question text, with the answer
instruction changed to allow a short reasoning prefix and require the
final line to be the JSON answer. Grading: the LAST {"answer":"X"} in the
response (fallback: frozen model_screening.parse_answer).

Outputs stage3/diag_reasoning_<model>.json; compares per-question correct
reps against the stage2 records. No existing record is modified.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import model_screening
from model_screening import (GAME_RULES, load_local_env,
                             load_pricing, parse_answer, cost_for_tokens)

API_URL = "https://api.openai.com/v1/chat/completions"
REPO = Path("/Users/Guest/Desktop/Evalutionary-Game-Theory-")
OUT_DIR = REPO / "stage3"
MODELS = ["gpt-4.1-mini-2025-04-14", "gpt-4.1-2025-04-14"]
REPS = 3
MAX_TOKENS = 512
TEMPERATURE, TOP_P = 0.7, 1.0
QUESTION_IDS = ["action_1", "action_4", "action_6", "action_9", "action_10",
                "harm_6", "score_4", "score_9", "fines_5", "fines_10"]


def diag_prompt(question: str) -> str:
    return (
        f"{GAME_RULES}\n\n"
        "Answer the following single question. You may reason briefly before "
        "answering. On the final line of your response, return only JSON in "
        "this exact format: {\"answer\":\"A\"}.\n"
        f"Question: {question}\n\n"
        "Use only the information provided in this prompt."
    )


def extract_final_answer(raw: str) -> str | None:
    """Last {"answer": "X"} in the response, else the frozen parser."""
    if raw is None:
        return None
    matches = re.findall(r'\{\s*"answer"\s*:\s*"([^"]+)"\s*\}', raw)
    if matches:
        return matches[-1].strip().upper()
    return parse_answer(raw)


def chat_completion(key, model, prompt):
    body = json.dumps({
        "model": model,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
        "tools": [],
        "tool_choice": "none",
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")
    request = urllib.request.Request(
        API_URL, data=body,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept-Encoding": "identity",
        },
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=180) as response:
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


def prior_correct_stages2(qid: str, model: str) -> int:
    path = OUT_DIR.parent / "stage2" / f"{model}.json"
    recs = json.load(open(path))["parts"]["comprehension"]
    return sum(1 for r in recs
               if r["id"] == qid and r["correct"])


def main() -> int:
    load_local_env()
    import os
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise SystemExit("OPENAI_API_KEY not set (.env in repo root).")
    pricing = load_pricing(REPO / "costs" / "model_screening_pricing.json")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bank = json.load(open(REPO / "stage2" / "bank.json"))
    by_id = {q["id"]: q for q in bank["questions"]}
    qs = [by_id[i] for i in QUESTION_IDS]

    for model in MODELS:
        print(f"\n=== {model}: {len(qs)} questions x {REPS} reps, "
              f"max_tokens={MAX_TOKENS} (reasoning allowed) ===", flush=True)
        rows = []
        in_tok = out_tok = 0
        errors = 0
        for q in qs:
            prompt = diag_prompt(q["question"])
            psha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            for rep in range(1, REPS + 1):
                try:
                    call = chat_completion(key, model, prompt)
                except urllib.error.HTTPError as exc:
                    detail = exc.read().decode("utf-8", "replace")[:500]
                    call = {"raw_text": None, "latency_seconds": None,
                            "finish_reason": None, "input_tokens": 0,
                            "output_tokens": 0,
                            "error": f"HTTP {exc.code}: {detail}",
                            "http_status": exc.code}
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    call = {"raw_text": None, "latency_seconds": None,
                            "finish_reason": None, "input_tokens": 0,
                            "output_tokens": 0,
                            "error": f"{type(exc).__name__}: {exc}",
                            "http_status": None}
                if call["error"]:
                    errors += 1
                raw = call["raw_text"]
                ans = extract_final_answer(raw)
                correct = (ans == q["answer"]) if raw is not None else False
                in_tok += call["input_tokens"]
                out_tok += call["output_tokens"]
                rows.append({
                    "id": q["id"], "skill": q["skill"], "rep": rep,
                    "prompt_sha256": psha,
                    "prompt_format": ("GAME_RULES (stage2, unchanged) + "
                                      "reasoning-allowed instruction + "
                                      "question text"),
                    "expected": q["answer"],
                    "answer": ans,
                    "correct": correct,
                    "raw_response": raw,
                    "call": {k: call[k] for k in
                             ("latency_seconds", "finish_reason",
                              "input_tokens", "output_tokens", "error",
                              "http_status")},
                })
                mark = "ok " if correct else ("ERR" if call["error"] else "WRONG")
                print(f"  {q['id']} rep{rep}: {mark} "
                      f"(answered {ans!r}, expected {q['answer']!r})",
                      flush=True)
        entry = pricing.get(model)
        cost = cost_for_tokens(in_tok, out_tok, entry) if entry else None
        rec = {
            "record": {
                "run": "stage3_diagnostic_reasoning",
                "purpose": "DIAGNOSTIC ONLY - not part of the comprehension gate",
                "model": model,
                "model_snapshot": model,
                "diagnostic": {
                    "questions": QUESTION_IDS,
                    "reps": REPS,
                    "max_tokens": MAX_TOKENS,
                    "temperature": TEMPERATURE,
                    "top_p": TOP_P,
                    "reasoning_allowed": True,
                },
            },
            "parts": {"diagnostic": rows},
            "metrics": {
                "calls": len(rows), "api_errors": errors,
                "correct": sum(1 for r in rows if r["correct"]),
                "usage": {"input_tokens": in_tok, "output_tokens": out_tok,
                          "total_tokens": in_tok + out_tok},
                "api_cost_usd": cost,
            },
        }
        out_path = OUT_DIR / f"diag_reasoning_{model}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"  saved {out_path}")

    # Comparison vs stage2 (frozen 64-token, no reasoning)
    print("\n=== per-question: correct reps, stage2 (frozen) -> diagnostic "
          "(reasoning, 512) ===")
    for qid in QUESTION_IDS:
        line = [f"{qid:<10}"]
        for model in MODELS:
            short = "mini" if "mini" in model else "4.1 "
            before = prior_correct_stages2(qid, model)
            after_recs = json.load(open(OUT_DIR / f"diag_reasoning_{model}.json"))["parts"]["diagnostic"]
            after = sum(1 for r in after_recs if r["id"] == qid and r["correct"])
            arrow = "  " if after >= before else "  "
            line.append(f"{short}: {before}/3 -> {after}/3")
        print("  " + "   ".join(line))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
