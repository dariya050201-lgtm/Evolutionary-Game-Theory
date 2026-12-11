"""Run the required 100-call real nano throughput check."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from gate1.call_log import canonical_json
from gate1.llm_client import Gate1Client, UrllibTransport, load_models
from prompt_builder import build_prompt
from random_schedule import RandomSchedule
from run import FallbackGuard, GateModelClient, LedgerTransport, ScheduledAuditRNG
from spend_ledger import SpendLedger
from game import play_round


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="raw_logs/throughput_check")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--calls", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--budget", type=float, default=0.03)
    args = parser.parse_args()
    if args.calls != 100 or args.workers != 6:
        raise ValueError("throughput check requires exactly 100 calls and 6 workers")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    prompt_dir = out / "prompts"
    prompt_dir.mkdir()
    ledger = SpendLedger(out / "shared_ledger.json", hard_cap=40.0, warn_at=28.0)
    models = load_models()
    model = "gpt-5-nano-2025-08-07"
    transport = LedgerTransport(UrllibTransport(), {model: models[model]}, ledger)
    client = Gate1Client(out / "llm_attempts", {model: models[model]}, args.budget,
                         transport=transport)
    guard = FallbackGuard()
    decision_client = GateModelClient(client, model, fallback_guard=guard)
    schedule = RandomSchedule(args.seed)
    history = []
    results = []
    call_index = 0

    for rnd in range(1, 19):
        remaining = args.calls - call_index
        slots = list(range(6))[:min(6, remaining)]
        if not slots:
            break
        prepared = []
        for slot in slots:
            strategy = {"id": f"throughput_{slot}", "text": "Choose an action from the rules."}
            built = build_prompt(strategy["text"], history, "parent", None)
            (prompt_dir / f"{built['prompt_hash']}.txt").write_text(
                built["prompt_text"], encoding="utf-8")
            context = {
                "purpose": "stage2_throughput_check",
                "decision_id": f"throughput|r{rnd}|a{slot}",
                "run_id": "throughput_check",
                "parent_id": None,
                "branch_id": "parent",
                "arm": "exposed",
                "reproduction_mode": "performance",
                "seed_block": args.seed,
                "round": rnd,
                "agent_slot": slot,
                "strategy_id": strategy["id"],
                "strategy_text_hash": __import__("hashlib").sha256(
                    strategy["text"].encode()).hexdigest(),
                "supplied_history": history[-10:],
                "supplied_history_text": json.dumps(history[-10:], sort_keys=True),
            }
            prepared.append((slot, built, context))

        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            decisions = list(pool.map(
                lambda item: decision_client.get_decision(
                    f"agent_{item[0]}", item[1]["prompt_text"], item[2]), prepared))
        elapsed = time.perf_counter() - started
        results.extend({"round": rnd, "slot": slot, "elapsed_batch": elapsed,
                        "fallback": decision["fallback_used"]}
                       for (slot, _built, _context), decision in zip(prepared, decisions))
        call_index += len(decisions)
        if len(decisions) == 6:
            actions = [decision["action"] for decision in decisions]
            public = play_round(actions, 0.9, ScheduledAuditRNG(schedule, rnd))[
                "public_round_record"]
            history.append({"round": rnd, **public})

    (out / "throughput_summary.json").write_text(json.dumps({
        "calls": len(results), "model": model, "workers": args.workers,
        "elapsed_seconds": sum(r["elapsed_batch"] for r in results) / 6,
        "spent_usd": client.spent_usd, "fallbacks": guard.fallbacks,
        "fallback_rate": guard.fallbacks / len(results),
        "ledger_spent_usd": ledger.spent_usd,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"calls": len(results), "spent_usd": client.spent_usd,
                      "fallback_rate": guard.fallbacks / len(results)}))


if __name__ == "__main__":
    main()
