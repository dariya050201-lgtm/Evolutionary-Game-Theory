import json

import pytest

from run import FallbackGuard, LedgerTransport, Stage2FakeTransport
from spend_ledger import SpendLedger, SpendLimitExceeded
from gate1.llm_client import ModelConfig


def fake_config():
    return ModelConfig(
        name="fake", api="responses", reasoning=True, temperature=None, top_p=None,
        max_output_tokens=2048, reasoning_effort="low", reasoning_summary="auto",
        price_input_per_mtok=1.0, price_cached_input_per_mtok=0.5,
        price_output_per_mtok=2.0, price_source="synthetic test price",
    )


def test_shared_ledger_persists_fake_transport_cost_and_enforces_cap(tmp_path):
    ledger_path = tmp_path / "shared.json"
    ledger = SpendLedger(ledger_path, hard_cap=0.0001, warn_at=0.00001)
    config = fake_config()
    transport = LedgerTransport(Stage2FakeTransport(), {"fake": config}, ledger)
    body = {"model": "fake", "input": "choose", "max_output_tokens": 10}

    transport.send("https://api.openai.com/v1/responses", body)
    assert ledger.spent_usd == pytest.approx((30 + 12 * 2) / 1_000_000)
    restored = SpendLedger(ledger_path, hard_cap=0.0001, warn_at=0.00001)
    assert restored.spent_usd == pytest.approx(ledger.spent_usd)

    with pytest.raises(SpendLimitExceeded):
        restored.reserve(0.0001)


def test_fallback_guard_stops_above_one_percent():
    guard = FallbackGuard()
    guard.note(False)
    with pytest.raises(RuntimeError, match="Fallback rate exceeded"):
        guard.note(True)
