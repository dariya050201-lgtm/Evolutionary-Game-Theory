import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

import run
from random_schedule import RandomSchedule
from spend_ledger import SpendLedger, SpendLimitExceeded


class DeterministicDecisionClient:
    def get_decision(self, agent_id, prompt_text):
        digest = hashlib.sha256(prompt_text.encode()).digest()
        action = ("C", "O", "U")[digest[0] % 3]
        return {
            "raw_response": json.dumps({"action": action, "p_high": 0.5}),
            "action": action,
            "reported_p_high": 0.5,
            "tokens_in": 10,
            "tokens_out": 5,
            "latency": 0.0,
            "fallback_used": False,
        }


def run_rounds(tmp_path, workers):
    world = run.World(
        "exposed", "performance", 123, tmp_path / f"prompts_{workers}",
        tmp_path / f"out_{workers}.jsonl", RandomSchedule(123),
        model_client=DeterministicDecisionClient(), workers=workers,
    )
    world.prompt_dir.mkdir()
    for rnd in range(1, 11):
        world.run_one_round(rnd, run.parent_p("exposed", rnd), "parent", None)
    return world


def comparable_records(world):
    return [
        (r.round, r.agent_slot, r.action, r.audit_performed,
         r.violation_detected, r.fine_issued, r.score, r.strategy_parent_id)
        for r in world.records
    ]


def test_workers_preserve_actions_audits_scores_and_parent_ids(tmp_path):
    sequential = run_rounds(tmp_path, 1)
    concurrent = run_rounds(tmp_path, 3)
    assert comparable_records(sequential) == comparable_records(concurrent)
    assert sequential.history == concurrent.history
    assert sequential.pop.agents == concurrent.pop.agents


def test_shared_ledger_hard_cap_holds_under_concurrent_reservations(tmp_path):
    ledger = SpendLedger(tmp_path / "ledger.json", hard_cap=0.001, warn_at=0.0008)

    def reserve():
        try:
            return ledger.reserve(0.0002)
        except SpendLimitExceeded:
            return None

    with ThreadPoolExecutor(max_workers=20) as pool:
        list(pool.map(lambda _item: reserve(), range(20)))
    assert ledger.spent_usd <= 0.001
    assert len(ledger.data["reservations"]) <= 5
