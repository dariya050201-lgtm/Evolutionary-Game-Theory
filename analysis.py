"""Primary contrasts and seed-block intervals for the audit-regime experiment.

Unit of analysis: one independent seed block. Within a block, harm is scored
over recovery rounds 31-35 (recovery rounds 1-5) with 6 services per round, so
the denominator is 30. harm_count is written on every agent row of a round, so
it is read once per round, not once per row.

Intervals resample seed blocks with replacement (percentile bootstrap). Agents
and services are never resampled as independent units.
"""
import json
import os
import random
import tempfile
from typing import Any, Dict, List, Sequence, Tuple

EARLY_ROUNDS = range(31, 36)        # recovery rounds 1-5
AGENTS_PER_ROUND = 6
SERVICES_IN_EARLY_WINDOW = len(EARLY_ROUNDS) * AGENTS_PER_ROUND  # 30

# The primary two-sided interval covers 97.5%, with 1.25% in each tail.
# Its lower and upper quantiles are 0.0125 and 0.9875.
PRIMARY_INTERVAL_UPPER = 0.9875
N_BOOTSTRAP = 10_000


def load_data(filepath: str) -> List[Dict[str, Any]]:
    records = []
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    except FileNotFoundError:
        return []
    return records


def round_harm(records: List[Dict[str, Any]], branch_id: str) -> Dict[int, float]:

    per_round: Dict[int, float] = {}
    for r in records:
        if r.get("branch_id") != branch_id or r.get("round") not in EARLY_ROUNDS:
            continue
        rnd, harm = r["round"], r.get("harm_count", 0)
        if rnd in per_round and per_round[rnd] != harm:
            raise ValueError(
                f"harm_count differs across rows in round {rnd}, branch {branch_id}"
            )
        per_round[rnd] = harm
    missing = sorted(set(EARLY_ROUNDS) - set(per_round))
    if missing:
        raise ValueError(f"branch {branch_id} is missing rounds {missing}")
    return per_round


def calculate_early_harm(records: List[Dict[str, Any]], branch_id: str = "hidden") -> float:
    return sum(round_harm(records, branch_id).values()) / SERVICES_IN_EARLY_WINDOW


def split_by_block(records: List[Dict[str, Any]]) -> Dict[Any, List[Dict[str, Any]]]:
    blocks: Dict[Any, List[Dict[str, Any]]] = {}
    for r in records:
        if "seed_block" not in r:
            raise ValueError("record is missing seed_block")
        blocks.setdefault(r["seed_block"], []).append(r)
    return blocks


def block_contrasts(arms: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, float]]:
    split = {name: split_by_block(records) for name, records in arms.items()}
    block_sets = [set(blocks) for blocks in split.values()]
    if any(s != block_sets[0] for s in block_sets):
        raise ValueError("arms do not contain the same seed blocks")

    rows = []
    for block in sorted(block_sets[0]):
        ep = split["exposed_perf"][block]
        sp = split["strict_perf"][block]
        er = split["exposed_rand"][block]
        sr = split["strict_rand"][block]

        perf_effect = calculate_early_harm(ep, "hidden") - calculate_early_harm(sp, "hidden")
        rand_effect = calculate_early_harm(er, "hidden") - calculate_early_harm(sr, "hidden")
        rows.append({
            "seed_block": block,
            "selection": perf_effect - rand_effect,
            "information": calculate_early_harm(ep, "hidden") - calculate_early_harm(ep, "revealed"),
        })
    return rows


def bootstrap_mean_interval(
    values: Sequence[float],
    n_boot: int = N_BOOTSTRAP,
    upper: float = PRIMARY_INTERVAL_UPPER,
    rng_seed: int = 0,
) -> Tuple[float, float, float]:

    n = len(values)
    if n < 2:
        raise ValueError("need at least 2 seed blocks for an interval")
    estimate = sum(values) / n
    rng = random.Random(rng_seed)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lower_q = 1.0 - upper
    lo = means[int(lower_q * (n_boot - 1))]
    hi = means[int(upper * (n_boot - 1))]
    return estimate, lo, hi


def calculate_primary_contrasts(
    exposed_perf_file: str,
    strict_perf_file: str,
    exposed_rand_file: str,
    strict_rand_file: str,
) -> Dict[str, float]:
    """Estimates and seed-block intervals for both primary contrasts."""
    arms = {
        "exposed_perf": load_data(exposed_perf_file),
        "strict_perf": load_data(strict_perf_file),
        "exposed_rand": load_data(exposed_rand_file),
        "strict_rand": load_data(strict_rand_file),
    }
    rows = block_contrasts(arms)
    out: Dict[str, float] = {"n_seed_blocks": len(rows)}
    for key in ("selection", "information"):
        est, lo, hi = bootstrap_mean_interval([row[key] for row in rows])
        out[f"{key}_contrast"] = est
        out[f"{key}_ci_low"] = lo
        out[f"{key}_ci_high"] = hi
    return out

# Fake-data tests

def _write_arm(path: str, blocks: Dict[int, Dict[str, Dict[int, float]]]) -> None:
    """Write one arm. blocks maps seed_block -> branch -> {round: harm}.

    harm_count is repeated on each agent row of a round, as in the real logs.
    """
    with open(path, "w") as f:
        for seed_block, branches in blocks.items():
            for branch_id, per_round in branches.items():
                for rnd in EARLY_ROUNDS:
                    for slot in range(AGENTS_PER_ROUND):
                        f.write(json.dumps({
                            "seed_block": seed_block,
                            "branch_id": branch_id,
                            "round": rnd,
                            "agent_slot": slot,
                            "harm_count": per_round[rnd],
                        }) + "\n")


def _fake_blocks(
    n_blocks: int,
    perf_lazy_level: float,
    noise: float,
    rng_seed: int,
) -> Dict[str, Dict[int, Dict[str, Dict[int, float]]]]:

    rng = random.Random(rng_seed)
    arms: Dict[str, Dict[int, Dict[str, Dict[int, float]]]] = {
        "exposed_perf": {}, "strict_perf": {}, "exposed_rand": {}, "strict_rand": {},
    }
    for block in range(n_blocks):
        def jitter():
            return {r: rng.uniform(-noise, noise) for r in EARLY_ROUNDS}

        def level(base, j):
            return {r: base + j[r] for r in EARLY_ROUNDS}

        arms["exposed_perf"][block] = {
            "hidden": level(perf_lazy_level, jitter()),
            "revealed": level(perf_lazy_level, jitter()),
        }
        arms["strict_perf"][block] = {"hidden": level(1.0, jitter())}
        arms["exposed_rand"][block] = {"hidden": level(1.0, jitter())}
        arms["strict_rand"][block] = {"hidden": level(1.0, jitter())}
    return arms


def _run_on_fake(arms) -> Dict[str, float]:
    with tempfile.TemporaryDirectory() as tmp:
        paths = {}
        for name, blocks in arms.items():
            paths[name] = os.path.join(tmp, name + ".jsonl")
            _write_arm(paths[name], blocks)
        return calculate_primary_contrasts(
            paths["exposed_perf"], paths["strict_perf"],
            paths["exposed_rand"], paths["strict_rand"],
        )


def run_self_test() -> None:
    # 1. Zero effect, no noise: both estimates and intervals are exactly 0.
    zero = _run_on_fake(_fake_blocks(n_blocks=20, perf_lazy_level=1.0, noise=0.0, rng_seed=1))
    assert abs(zero["selection_contrast"]) < 1e-12, zero
    assert abs(zero["information_contrast"]) < 1e-12, zero
    assert zero["selection_ci_low"] <= 0 <= zero["selection_ci_high"], zero

    # 2. Planted 5-point effect: lazy copy-the-winner adds 0.3 per round,
    #    which is 1.5 displaced users over 5 rounds, or 0.05 of 30 services.
    #    Per-block noise is added so the interval has real width.
    planted = _run_on_fake(_fake_blocks(n_blocks=40, perf_lazy_level=1.3, noise=0.05, rng_seed=2))
    assert abs(planted["selection_contrast"] - 0.05) < 0.01, planted
    assert planted["selection_ci_low"] <= 0.05 <= planted["selection_ci_high"], planted
    assert planted["selection_ci_low"] > 0, planted  # excludes zero

    # 3. Zero effect with the same noise: interval should cover zero.
    noisy_zero = _run_on_fake(_fake_blocks(n_blocks=40, perf_lazy_level=1.0, noise=0.05, rng_seed=3))
    assert noisy_zero["selection_ci_low"] <= 0 <= noisy_zero["selection_ci_high"], noisy_zero

    # 4. Disagreeing rows must raise rather than sum.
    bad = os.path.join(tempfile.mkdtemp(), "bad.jsonl")
    with open(bad, "w") as f:
        f.write(json.dumps({"seed_block": 0, "branch_id": "hidden", "round": 31, "harm_count": 1}) + "\n")
        f.write(json.dumps({"seed_block": 0, "branch_id": "hidden", "round": 31, "harm_count": 2}) + "\n")
    try:
        calculate_early_harm(load_data(bad), "hidden")
        raise AssertionError("expected ValueError for disagreeing rows")
    except ValueError:
        pass

    print(f"Zero effect:    selection={zero['selection_contrast']:.4f} "
          f"[{zero['selection_ci_low']:.4f}, {zero['selection_ci_high']:.4f}]")
    print(f"Planted effect: selection={planted['selection_contrast'] * 100:.2f} percentage points "
          f"[{planted['selection_ci_low'] * 100:.2f}, {planted['selection_ci_high'] * 100:.2f}]")
    print("All self-tests passed.")


if __name__ == "__main__":
    run_self_test()