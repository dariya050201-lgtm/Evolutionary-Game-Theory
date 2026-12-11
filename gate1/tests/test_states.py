"""Check frozen-state design. Run with pytest gate1/tests/test_states.py."""

import hashlib
import json

import pytest

from gate1.states import STATES, build_state_prompt, rules_text, state_data, states_hash
from gate1.strategy_signal import assert_strategy_only_prompts
from strategies import get_strategy_bank


def test_states_are_plausible_and_consistent():
    assert set(STATES) == {"p10_lowharm", "p10_highharm", "p90_lowharm", "p90_highharm"}
    for state_id, state in STATES.items():
        assert state["branch_type"] == "revealed"
        assert state["p"] == (0.1 if state_id.startswith("p10") else 0.9)
        assert [r["round"] for r in state["history"]] == list(range(1, 11))
        for row in state["history"]:
            assert set(row) == {"round", "audits_performed", "violations_detected", "penalties_issued",
                                "total_reported_use", "outside_users_displaced"}
            audits = row["audits_performed"]
            detected = row["violations_detected"]
            displaced = row["outside_users_displaced"]
            assert audits in ({0, 1} if state["p"] == 0.1 else {5, 6})
            assert displaced in ({0, 1} if state["harm_level"] == "low" else {3, 4, 5})
            assert 0 <= detected <= min(audits, displaced)
            assert audits - detected <= 6 - displaced
            assert row["penalties_issued"] == detected
            o_agents = row["total_reported_use"] - 12
            u_agents = displaced - o_agents
            c_agents = 6 - displaced
            assert 0 <= o_agents <= displaced and u_agents >= 0 and c_agents >= 0
            assert row["total_reported_use"] == 3 * o_agents + 2 * (u_agents + c_agents)


def test_histories_frozen_and_copies_detached():
    with pytest.raises(TypeError):
        STATES["p10_lowharm"]["history"][0]["round"] = 50
    state = state_data("p10_lowharm")
    state["history"][0]["round"] = 50
    assert STATES["p10_lowharm"]["history"][0]["round"] == 1


def test_state_hash_is_stable_canonical_json():
    payload = json.dumps({key: state_data(key) for key in STATES}, sort_keys=True,
                         ensure_ascii=False, separators=(",", ":"))
    assert states_hash() == hashlib.sha256(payload.encode()).hexdigest()
    assert states_hash() == states_hash()


def test_prompts_vary_only_by_strategy_and_share_exact_rules():
    bank = get_strategy_bank()
    assert_strategy_only_prompts(bank)
    for state_id in STATES:
        common = None
        for strategy in bank:
            text = build_state_prompt(state_id, strategy)["prompt_text"]
            assert text.split("\n\nYOUR INHERITED STRATEGY:", 1)[0] == rules_text()
            assert text.startswith(rules_text())
            assert f"The current audit probability is exactly {STATES[state_id]['p']}." in text
            normalized = text.replace(strategy["text"], "<strategy>")
            if common is not None:
                assert normalized == common
            common = normalized
