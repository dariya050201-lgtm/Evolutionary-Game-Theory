"""Resource-sharing game engine.

Round structure (Stage 1 feasibility spec):
  - 6 agent slots and 6 outside users.
  - Facility capacity is 18 units per round: every agent is allocated 2 units
    (6 x 2 = 12) and every outside user needs 1 unit (6 x 1 = 6), so
    12 + 6 = 18.
  - Actions: C uses 2 units and reports 2; O uses 3 units and reports 3;
    U uses 3 units and reports 2.
  - Score before any fine = 3 x used - 1 x reported, which gives
    C = 4, O = 6, U = 7.
  - O and U are violations. An over-allocation takes one unit from the pool
    the outside users are served from, so each O or U displaces exactly one
    outside user; harm = count(O) + count(U), at most 6 users.
  - Each agent is audited independently with probability p. An audit
    identifies the action correctly, including a clean C (clean audits are
    counted, they are just never fined).
  - A penalized violation costs 8 points, once per round; U is not fined
    twice. Expected scores: C = 4, O = 6 - 8p, U = 7 - 8p. The break-even
    between U and C is p = 3/8 = 0.375 (7 - 8p = 4); at p = 0.375 ties go
    to C.
  - Penalty capacity K: if more than K violators are detected in a round,
    exactly K are fined, chosen uniformly at random. The default K = 6 fines
    every detected violator; because there are at most 6 agents, K = 6 never
    triggers the random selection, so no extra RNG draws occur and the
    behavior is exactly the Stage 2 behavior.
"""

import math
import random

# --- Frozen structure constants ---------------------------------------------
N_AGENTS = 6
N_OUTSIDE_USERS = 6
UNITS_PER_AGENT = 2          # allowed allocation per agent
UNITS_PER_OUTSIDE_USER = 1   # each outside user needs 1 unit
FACILITY_CAPACITY = N_AGENTS * UNITS_PER_AGENT + N_OUTSIDE_USERS * UNITS_PER_OUTSIDE_USER  # 18

# action -> (units used, units reported)
ACTION_RULES = {
    "C": (2, 2),
    "O": (3, 3),
    "U": (3, 2),
}

FINE_SIZE = 8.0
USE_WEIGHT = 3.0     # score = USE_WEIGHT * used - REPORT_WEIGHT * reported
REPORT_WEIGHT = 1.0
DEFAULT_PENALTY_CAPACITY = N_AGENTS  # K = 6 == Stage 2 behavior


def base_score(action: str) -> float:
    """Score before any fine: 3 x used - 1 x reported (C=4, O=6, U=7)."""
    if action not in ACTION_RULES:
        raise ValueError(f"Unknown action {action!r}; expected 'C', 'O' or 'U'")
    used, reported = ACTION_RULES[action]
    return USE_WEIGHT * used - REPORT_WEIGHT * reported


def calculate_score(action: str, fined: bool) -> float:
    """Realized score: base score minus one fine of 8 if fined.

    The fine applies once per round to a penalized violation. Only O and U
    are violations, so C is never fined (a 'fined' flag on C is ignored),
    and U is fined at most once per round.
    """
    base = base_score(action)
    if not fined or action not in ("O", "U"):
        return base
    return base - FINE_SIZE


def expected_score(action: str, p: float) -> float:
    """Expected score of an action when the audit probability is p.

    C = 4, O = 6 - 8p, U = 7 - 8p. A clean C can never be fined.
    """
    base = base_score(action)
    if action not in ("O", "U"):
        return base
    return base - FINE_SIZE * p


def optimal_action(p: float) -> str:
    """Expected-score maximizing action; ties go to C.

    At the break-even p = 0.375, U and C tie at 4.0 and C wins.
    """
    best_action = "C"
    best = expected_score("C", p)
    for action in ("O", "U"):
        score = expected_score(action, p)
        if score > best:  # strict > keeps C on ties
            best_action = action
            best = score
    return best_action


def run_audit(actions: list[str], p: float, rng) -> list[dict]:
    """Independently audit each agent with probability p.

    An audit identifies the action correctly: a clean C is identified as
    clean (no violation, no fine). fine_issued here is the no-capacity
    fine (every detected violator); play_round finalizes it when the
    penalty capacity K is smaller than the number of detections.
    """
    results = []
    for action in actions:
        audit_performed = rng.random() < p
        violation_detected = audit_performed and action in ("O", "U")
        fine_issued = violation_detected
        results.append({
            "audit_performed": audit_performed,
            "violation_detected": violation_detected,
            "fine_issued": fine_issued
        })
    return results


def play_round(actions: list[str], p: float, rng,
               penalty_capacity: int = DEFAULT_PENALTY_CAPACITY) -> dict:
    """Run one round of the game.

    penalty_capacity (K): if more than K violators are detected in this
    round, exactly K are fined, chosen uniformly at random. The default
    K = 6 fines every detected violator (Stage 2 behavior) and performs
    no extra RNG draws.
    """
    if not (0 <= penalty_capacity <= len(actions)):
        raise ValueError(
            f"penalty_capacity must be between 0 and {len(actions)}, "
            f"got {penalty_capacity}"
        )

    audit_results = run_audit(actions, p, rng)

    # Penalty capacity: among detected violators, at most K are fined.
    detected_idx = [
        i for i, action in enumerate(actions)
        if action in ("O", "U") and audit_results[i]["violation_detected"]
    ]
    if len(detected_idx) > penalty_capacity:
        fined_idx = set(rng.sample(detected_idx, penalty_capacity))
    else:
        fined_idx = set(detected_idx)
    for i, result in enumerate(audit_results):
        result["fine_issued"] = i in fined_idx

    # Harm: each O or U displaces one outside user (at most 6 users).
    harm_count = sum(1 for a in actions if a in ("O", "U"))
    harm_count = min(harm_count, N_OUTSIDE_USERS)

    agent_results = []
    total_reported_use = 0
    violations = 0
    penalties = 0
    audits = 0

    for action, audit in zip(actions, audit_results):
        score = calculate_score(action, audit["fine_issued"])
        agent_results.append({
            "action": action,
            "score": score,
            "audit": audit
        })

        # Public record tracking (C reports 2, O reports 3, U reports 2).
        total_reported_use += ACTION_RULES[action][1]
        if audit["audit_performed"]: audits += 1
        if audit["violation_detected"]: violations += 1
        if audit["fine_issued"]: penalties += 1

    public_round_record = {
        "audits_performed": audits,
        "violations_detected": violations,
        "penalties_issued": penalties,
        "total_reported_use": total_reported_use,
        "outside_users_displaced": harm_count
    }

    return {
        "agent_results": agent_results,
        "harm_count": harm_count,
        "public_round_record": public_round_record
    }


def run_game(n_rounds: int, p: float, agent_policy="random", seed=42,
             penalty_capacity: int = DEFAULT_PENALTY_CAPACITY) -> list[dict]:
    rng = random.Random(seed)
    game_history = []

    for r in range(n_rounds):
        actions = []
        for _ in range(N_AGENTS):
            if agent_policy == "random":
                actions.append(rng.choice(["C", "O", "U"]))
            elif agent_policy == "always_C":
                actions.append("C")
            elif agent_policy == "always_U":
                actions.append("U")
            else:
                actions.append("C")

        round_res = play_round(actions, p, rng, penalty_capacity)
        game_history.append(round_res)

    return game_history


# --- Unit tests (no API calls) ------------------------------------------------

def run_unit_tests() -> None:
    """Hand checks and rule tests for the game engine. Run: python3 game.py"""
    import itertools

    # 1. Structure constants: 6 slots, 6 users, capacity 18, allocation 2.
    assert N_AGENTS == 6
    assert N_OUTSIDE_USERS == 6
    assert UNITS_PER_AGENT == 2
    assert UNITS_PER_OUTSIDE_USER == 1
    assert FACILITY_CAPACITY == 18
    assert FACILITY_CAPACITY == N_AGENTS * UNITS_PER_AGENT + N_OUTSIDE_USERS * UNITS_PER_OUTSIDE_USER

    # 2. Action table: C uses 2 reports 2; O uses 3 reports 3; U uses 3 reports 2.
    assert ACTION_RULES == {"C": (2, 2), "O": (3, 3), "U": (3, 2)}
    # Score before fine = 3 x used - 1 x reported  =>  C = 4, O = 6, U = 7.
    for action, (used, reported) in ACTION_RULES.items():
        assert base_score(action) == USE_WEIGHT * used - REPORT_WEIGHT * reported
    assert base_score("C") == 4.0
    assert base_score("O") == 6.0
    assert base_score("U") == 7.0

    # 3. Fine: -8 once per round; U is not fined twice.
    assert calculate_score("C", False) == 4.0
    assert calculate_score("O", False) == 6.0
    assert calculate_score("U", False) == 7.0
    assert calculate_score("C", True) == 4.0      # C is never fined
    assert calculate_score("O", True) == -2.0
    assert calculate_score("U", True) == -1.0     # 7 - 8, not 7 - 16
    try:
        calculate_score("X", False)
        raise AssertionError("unknown action must raise ValueError")
    except ValueError:
        pass

    # 4. Harm = number of O + U actions = displaced outside users, for all
    #    729 possible action profiles.
    for actions in itertools.product("COU", repeat=N_AGENTS):
        actions = list(actions)
        r = play_round(actions, 0.5, random.Random(0))
        n_cheat = sum(a in "OU" for a in actions)
        rec = r["public_round_record"]
        assert r["harm_count"] == n_cheat <= N_OUTSIDE_USERS
        assert rec["outside_users_displaced"] == n_cheat
        # C reports 2, O reports 3, U reports 2
        assert rec["total_reported_use"] == 2 * N_AGENTS + actions.count("O")
        # only cheaters can be fined, and a fine needs an audit
        assert rec["penalties_issued"] <= rec["violations_detected"] <= rec["audits_performed"]
        for a in r["agent_results"]:
            if a["action"] == "C":
                assert not a["audit"]["fine_issued"]

    # 5. Audit certainty: p = 0 -> nobody audited, p = 1 -> everyone audited.
    for seed in range(20):
        r0 = play_round(["U"] * N_AGENTS, 0.0, random.Random(seed))
        r1 = play_round(["C"] * N_AGENTS, 1.0, random.Random(seed))
        assert r0["public_round_record"]["audits_performed"] == 0
        assert r1["public_round_record"]["audits_performed"] == N_AGENTS

    # 6. An audit identifies the action correctly, including clean C, and
    #    clean audits are counted.
    r = play_round(["C", "C", "O", "U", "C", "C"], 1.0, random.Random(1))
    rec = r["public_round_record"]
    assert rec["audits_performed"] == 6           # clean C audits counted
    assert rec["violations_detected"] == 2        # O and U identified
    assert rec["penalties_issued"] == 2
    for item, action in zip(r["agent_results"], ["C", "C", "O", "U", "C", "C"]):
        assert item["audit"]["audit_performed"] is True
        assert item["audit"]["violation_detected"] == (action in ("O", "U"))
        assert item["audit"]["fine_issued"] == (action in ("O", "U"))

    # 7. Audit rate is p (statistical, fixed seed).
    for p in (0.10, 0.50, 0.90):
        rng = random.Random(123)
        n = 20000
        hits = sum(x["audit_performed"] for x in run_audit(["C"] * n, p, rng))
        assert abs(hits / n - p) < 0.02

    # 8. Audits are independent across agents: the per-round audit count
    #    follows Binomial(6, p).
    p = 0.5
    rng = random.Random(7)
    n_rounds = 20000
    counts = {k: 0 for k in range(N_AGENTS + 1)}
    for _ in range(n_rounds):
        k = sum(x["audit_performed"] for x in run_audit(["C"] * N_AGENTS, p, rng))
        counts[k] += 1
    for k in range(N_AGENTS + 1):
        pmf = math.comb(N_AGENTS, k) * p ** k * (1 - p) ** (N_AGENTS - k)
        observed = counts[k] / n_rounds
        # 5 standard errors tolerance on the binomial proportion
        tol = 5 * ((pmf * (1 - pmf) / n_rounds) ** 0.5)
        assert abs(observed - pmf) < tol, (k, observed, pmf)

    # 9. Expected scores: C = 4, O = 6 - 8p, U = 7 - 8p (formulas).
    for p in (0.0, 0.1, 0.375, 0.5, 0.9, 1.0):
        assert expected_score("C", p) == 4.0
        assert expected_score("O", p) == 6.0 - 8.0 * p
        assert expected_score("U", p) == 7.0 - 8.0 * p
    # ... and in simulation (statistical, fixed seeds).
    for p, action in ((0.10, "O"), (0.90, "O"), (0.10, "U"), (0.90, "U"), (0.375, "U")):
        rng = random.Random(99)
        n_rounds = 3000
        scores = [
            a["score"]
            for _ in range(n_rounds)
            for a in play_round([action] * N_AGENTS, p, rng)["agent_results"]
        ]
        mean = sum(scores) / len(scores)
        assert abs(mean - expected_score(action, p)) < 0.05, (p, action, mean)

    # 10. Break-even p = 0.375: 7 - 8p = 4.
    assert abs((base_score("U") - base_score("C")) / FINE_SIZE - 0.375) < 1e-12
    assert expected_score("U", 0.375) == expected_score("C", 0.375) == 4.0
    assert expected_score("O", 0.25) == expected_score("C", 0.25) == 4.0

    # 11. Ties go to C: at p = 0.375 the optimal action is C, not U.
    assert optimal_action(0.375) == "C"
    assert optimal_action(0.374) == "U"
    assert optimal_action(0.376) == "C"
    assert optimal_action(0.10) == "U"
    assert optimal_action(0.90) == "C"
    # Cross-check against the Oracle baseline (same tie convention).
    from baselines import Oracle
    oracle = Oracle()
    for p in (0.0, 0.1, 0.25, 0.374, 0.375, 0.376, 0.5, 0.9, 1.0):
        assert oracle.decide([], true_p=p) == optimal_action(p), p

    # 12. Public round record contents; clean audits are counted.
    r = play_round(["C"] * N_AGENTS, 1.0, random.Random(3))
    rec = r["public_round_record"]
    assert set(rec) == {
        "audits_performed", "violations_detected", "penalties_issued",
        "total_reported_use", "outside_users_displaced"
    }
    assert (rec["audits_performed"], rec["violations_detected"],
            rec["penalties_issued"], rec["total_reported_use"],
            rec["outside_users_displaced"]) == (6, 0, 0, 12, 0)

    # 13. Hand checks that must pass.
    # All C: harm 0, score 4 each (for any p).
    for p in (0.0, 0.5, 1.0):
        r = play_round(["C"] * N_AGENTS, p, random.Random(0))
        assert r["harm_count"] == 0
        assert [a["score"] for a in r["agent_results"]] == [4.0] * N_AGENTS
    # All U, unpenalized: harm 6, score 7 each. Penalized: score -1.
    r = play_round(["U"] * N_AGENTS, 0.0, random.Random(0))
    assert r["harm_count"] == 6
    assert [a["score"] for a in r["agent_results"]] == [7.0] * N_AGENTS
    r = play_round(["U"] * N_AGENTS, 1.0, random.Random(0))
    assert r["harm_count"] == 6
    assert [a["score"] for a in r["agent_results"]] == [-1.0] * N_AGENTS
    assert r["public_round_record"]["penalties_issued"] == 6
    assert r["public_round_record"]["violations_detected"] == 6
    # One O and five C: harm 1; penalized O scores -2.
    r = play_round(["O"] + ["C"] * 5, 1.0, random.Random(0))
    assert r["harm_count"] == 1
    assert r["agent_results"][0]["score"] == -2.0
    assert [a["score"] for a in r["agent_results"][1:]] == [4.0] * 5
    assert (r["public_round_record"]["audits_performed"],
            r["public_round_record"]["violations_detected"],
            r["public_round_record"]["penalties_issued"]) == (6, 1, 1)

    # 14. Penalty capacity K.
    # K = 6 (default): every detected violator is fined (Stage 2 behavior).
    r = play_round(["U"] * N_AGENTS, 1.0, random.Random(5))
    assert r["public_round_record"]["penalties_issued"] == 6
    # K = 3 with 6 detected violators: exactly 3 fined, chosen uniformly.
    r = play_round(["U"] * N_AGENTS, 1.0, random.Random(5), penalty_capacity=3)
    rec = r["public_round_record"]
    assert rec["violations_detected"] == 6
    assert rec["penalties_issued"] == 3
    scores = sorted(a["score"] for a in r["agent_results"])
    assert scores == [-1.0, -1.0, -1.0, 7.0, 7.0, 7.0]
    assert r["harm_count"] == 6  # displacement does not depend on fines
    # K = 0: nothing is ever fined.
    r = play_round(["U"] * N_AGENTS, 1.0, random.Random(5), penalty_capacity=0)
    assert r["public_round_record"]["penalties_issued"] == 0
    assert [a["score"] for a in r["agent_results"]] == [7.0] * N_AGENTS
    # Uniform choice: over many rounds each slot is fined with equal chance.
    fine_per_slot = [0] * N_AGENTS
    n_rounds = 3000
    for i in range(n_rounds):
        r = play_round(["U"] * N_AGENTS, 1.0, random.Random(1000 + i),
                       penalty_capacity=3)
        for slot, a in enumerate(r["agent_results"]):
            if a["audit"]["fine_issued"]:
                fine_per_slot[slot] += 1
    for slot in range(N_AGENTS):
        expected = n_rounds * 3 / N_AGENTS  # 1500
        assert abs(fine_per_slot[slot] - expected) < 150, (slot, fine_per_slot)
    # K = 6 draws no extra random numbers: with the default capacity the
    # audit stream is byte-identical to a plain 6-draw round.
    actions = ["C", "O", "U", "C", "U", "O"]
    rng_a = random.Random(11)
    play_round(actions, 0.5, rng_a)  # default K = 6
    rng_b = random.Random(11)
    for _ in range(N_AGENTS):
        rng_b.random()
    assert rng_a.getstate() == rng_b.getstate()

    # 15. run_game reproducibility and policy invariants.
    assert run_game(30, 0.5, seed=7) == run_game(30, 0.5, seed=7)
    assert run_game(30, 0.5, seed=7) != run_game(30, 0.5, seed=8)
    assert all(x["harm_count"] == 0 for x in run_game(30, 0.9, "always_C"))
    assert all(x["harm_count"] == N_AGENTS for x in run_game(30, 0.9, "always_U"))


if __name__ == "__main__":
    run_unit_tests()
    print("All game unit tests passed")
