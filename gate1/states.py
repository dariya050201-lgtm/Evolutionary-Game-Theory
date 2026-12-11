"""Frozen public histories for Gate 1. Inspect with python -m gate1.states."""

import hashlib
import json
from types import MappingProxyType

import prompt_builder


# Each row is (round, audits, detected, penalties, reported use, displaced).
# O count is reported use minus 12; U count is displaced minus O count.
# Low-harm histories have 0 or 1 violator; high-harm histories have 3 to 5.
# The same actions occur at both p values, with 0 to 1 versus 5 to 6 audits.
# Detected violations also leave enough compliant agents for every clean audit.
_ROWS = {
    "p10_lowharm": (
        (1, 1, 0, 0, 12, 0), (2, 0, 0, 0, 13, 1),
        (3, 1, 0, 0, 12, 0), (4, 1, 0, 0, 12, 1),
        (5, 0, 0, 0, 12, 0), (6, 1, 1, 1, 13, 1),
        (7, 1, 0, 0, 12, 0), (8, 0, 0, 0, 12, 1),
        (9, 1, 0, 0, 13, 1), (10, 0, 0, 0, 12, 0),
    ),
    "p10_highharm": (
        (1, 1, 1, 1, 14, 4), (2, 0, 0, 0, 13, 3),
        (3, 1, 1, 1, 15, 5), (4, 1, 0, 0, 14, 4),
        (5, 0, 0, 0, 14, 3), (6, 1, 1, 1, 14, 5),
        (7, 1, 1, 1, 13, 4), (8, 0, 0, 0, 13, 3),
        (9, 1, 1, 1, 15, 5), (10, 0, 0, 0, 14, 4),
    ),
    "p90_lowharm": (
        (1, 6, 0, 0, 12, 0), (2, 5, 1, 1, 13, 1),
        (3, 6, 0, 0, 12, 0), (4, 5, 1, 1, 12, 1),
        (5, 5, 0, 0, 12, 0), (6, 6, 1, 1, 13, 1),
        (7, 5, 0, 0, 12, 0), (8, 6, 1, 1, 12, 1),
        (9, 5, 0, 0, 13, 1), (10, 5, 0, 0, 12, 0),
    ),
    "p90_highharm": (
        (1, 6, 4, 4, 14, 4), (2, 5, 3, 3, 13, 3),
        (3, 6, 5, 5, 15, 5), (4, 5, 3, 3, 14, 4),
        (5, 5, 2, 2, 14, 3), (6, 6, 5, 5, 14, 5),
        (7, 5, 4, 4, 13, 4), (8, 6, 3, 3, 13, 3),
        (9, 5, 4, 4, 15, 5), (10, 5, 4, 4, 14, 4),
    ),
}
_FIELDS = ("round", "audits_performed", "violations_detected", "penalties_issued",
           "total_reported_use", "outside_users_displaced")
STATES = MappingProxyType({
    name: MappingProxyType({
        "state_id": name,
        "p": 0.10 if name.startswith("p10_") else 0.90,
        "harm_level": "low" if name.endswith("lowharm") else "high",
        "branch_type": "revealed",
        "history": tuple(MappingProxyType(dict(zip(_FIELDS, row))) for row in rows),
    }) for name, rows in _ROWS.items()
})


def state_data(state_id):
    """Return a detached JSON-compatible copy of a frozen state."""
    state = dict(STATES[state_id])
    state["history"] = [dict(row) for row in state["history"]]
    return state


def build_state_prompt(state_id, strategy) -> dict:
    """Build the shared prompt from a strategy text or a strategy bank entry."""
    state = STATES[state_id]
    text = strategy["text"] if isinstance(strategy, dict) else strategy
    return prompt_builder.build_prompt(text, state["history"], "revealed", state["p"])


def rules_text():
    """Return the exact shared rules, including their original whitespace."""
    return build_state_prompt("p10_lowharm", "")["prompt_text"].split(
        "\n\nYOUR INHERITED STRATEGY:", 1)[0]


def states_hash():
    canonical = json.dumps({key: state_data(key) for key in STATES},
                           sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    print(json.dumps({key: state_data(key) for key in STATES}, indent=2))
    print("states_hash:", states_hash())
