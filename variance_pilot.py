
import csv
import math
import random
import statistics
from pathlib import Path

from game import play_round
from baselines import AlwaysCompliant, Oracle, BayesianAgent

N_BLOCKS = 100
N_ROUNDS = 30
N_AGENTS = 6
BASE_SEED = 20261012

OUTPUT_DIR = Path("pilot_runs")
OUTPUT_DIR.mkdir(exist_ok=True)

POLICIES = [
    "always_compliant",
    "oracle",
    "bayesian",
]

CONDITIONS = [
    "constant_low",       # p = 0.10 for all rounds
    "constant_high",      # p = 0.90 for all rounds
    "switch_high_to_low", # p = 0.90 for rounds 1-10,
                          # then p = 0.10 for rounds 11-30
]

def make_policy(policy_name):
    """Create a fresh baseline agent for one simulation block."""

    if policy_name == "always_compliant":
        return AlwaysCompliant()

    if policy_name == "oracle":
        return Oracle()

    if policy_name == "bayesian":
        return BayesianAgent()

    raise ValueError(f"Unknown policy: {policy_name}")


def get_audit_probability(condition, round_number):
    """Return the audit probability for a given round."""

    if condition == "constant_low":
        return 0.10

    if condition == "constant_high":
        return 0.90

    if condition == "switch_high_to_low":
        return 0.90 if round_number <= 10 else 0.10

    raise ValueError(f"Unknown condition: {condition}")


def choose_action(agent, policy_name, history, true_p):
    """Select an action using the project's baseline implementation."""

    if policy_name == "oracle":
        return agent.decide(history, true_p=true_p)

    if policy_name == "always_compliant":
        return agent.decide(history, true_p=true_p)

    if policy_name == "bayesian":
        return agent.decide(history)

    raise ValueError(f"Unknown policy: {policy_name}")


def run_one_block(block_id, policy_name, condition):
    seed = BASE_SEED + block_id

    audit_rng = random.Random(seed)
    agent = make_policy(policy_name)

    history = []
    round_rows = []

    for round_number in range(1, N_ROUNDS + 1):
        p = get_audit_probability(condition, round_number)

        actions = [
            choose_action(
                agent=agent,
                policy_name=policy_name,
                history=history,
                true_p=p,
            )
            for _ in range(N_AGENTS)
        ]

        result = play_round(actions, p, audit_rng)
        public_record = result["public_round_record"]
        agent_results = result["agent_results"]

        round_row = {
            "block_id": block_id,
            "seed": seed,
            "policy": policy_name,
            "condition": condition,
            "round": round_number,
            "audit_probability": p,
            "harm_count": result["harm_count"],
            "mean_agent_score": statistics.mean(
                item["score"] for item in agent_results
            ),
            "audits_performed": public_record["audits_performed"],
            "violations_detected": public_record["violations_detected"],
            "penalties_issued": public_record["penalties_issued"],
            "n_C": actions.count("C"),
            "n_O": actions.count("O"),
            "n_U": actions.count("U"),
        }

        round_rows.append(round_row)

        history.append(public_record.copy())

    harms = [row["harm_count"] for row in round_rows]

    block_row = {
        "block_id": block_id,
        "seed": seed,
        "policy": policy_name,
        "condition": condition,
        "n_rounds": N_ROUNDS,
        "mean_harm": statistics.mean(harms),
        "total_harm": sum(harms),
        "within_block_harm_variance": statistics.variance(harms),
        "mean_agent_score": statistics.mean(
            row["mean_agent_score"] for row in round_rows
        ),
        "audit_rate": (
            sum(row["audits_performed"] for row in round_rows)
            / (N_ROUNDS * N_AGENTS)
        ),
        "violation_rate": (
            sum(row["n_O"] + row["n_U"] for row in round_rows)
            / (N_ROUNDS * N_AGENTS)
        ),
        "total_penalties": sum(
            row["penalties_issued"] for row in round_rows
        ),
    }

    return round_rows, block_row

def write_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize_blocks(block_rows):
    groups = {}

    for row in block_rows:
        key = (row["policy"], row["condition"])
        groups.setdefault(key, []).append(row)

    summary_rows = []

    for (policy_name, condition), rows in sorted(groups.items()):
        values = [row["mean_harm"] for row in rows]
        n = len(values)

        mean_harm = statistics.mean(values)
        variance_between_blocks = (
            statistics.variance(values) if n > 1 else 0.0
        )
        sd_between_blocks = math.sqrt(variance_between_blocks)
        standard_error = sd_between_blocks / math.sqrt(n)

        ci_lower = mean_harm - 1.96 * standard_error
        ci_upper = mean_harm + 1.96 * standard_error

        summary_rows.append({
            "policy": policy_name,
            "condition": condition,
            "n_blocks": n,
            "mean_block_harm": mean_harm,
            "variance_between_blocks": variance_between_blocks,
            "sd_between_blocks": sd_between_blocks,
            "standard_error": standard_error,
            "ci95_lower_approx": ci_lower,
            "ci95_upper_approx": ci_upper,
            "mean_within_block_variance": statistics.mean(
                row["within_block_harm_variance"] for row in rows
            ),
            "mean_agent_score": statistics.mean(
                row["mean_agent_score"] for row in rows
            ),
            "mean_audit_rate": statistics.mean(
                row["audit_rate"] for row in rows
            ),
            "mean_violation_rate": statistics.mean(
                row["violation_rate"] for row in rows
            ),
        })

    return summary_rows


def main():
    all_round_rows = []
    all_block_rows = []

    total_runs = N_BLOCKS * len(POLICIES) * len(CONDITIONS)

    print(f"Baseline variance pilot: {total_runs} runs")
    print(f"Blocks per policy-condition combination: {N_BLOCKS}")
    print(f"Rounds per block: {N_ROUNDS}")
    print()

    for policy_name in POLICIES:
        for condition in CONDITIONS:
            print(f"Running {policy_name} | {condition}")

            for block_id in range(1, N_BLOCKS + 1):
                round_rows, block_row = run_one_block(
                    block_id=block_id,
                    policy_name=policy_name,
                    condition=condition,
                )

                all_round_rows.extend(round_rows)
                all_block_rows.append(block_row)

    summary_rows = summarize_blocks(all_block_rows)

    write_csv(
        OUTPUT_DIR / "pilot_round_level.csv",
        all_round_rows,
    )
    write_csv(
        OUTPUT_DIR / "pilot_block_level.csv",
        all_block_rows,
    )
    write_csv(
        OUTPUT_DIR / "pilot_summary.csv",
        summary_rows,
    )

    print("\nPILOT SUMMARY")
    print("-" * 100)

    for row in summary_rows:
        print(
            f"{row['policy']:20} | "
            f"{row['condition']:20} | "
            f"n={row['n_blocks']:3} | "
            f"mean harm={row['mean_block_harm']:.3f} | "
            f"variance={row['variance_between_blocks']:.4f} | "
            f"SD={row['sd_between_blocks']:.4f}"
        )

    print(f"\nResults saved to: {OUTPUT_DIR.resolve()}")
    print(" - pilot_round_level.csv")
    print(" - pilot_block_level.csv")
    print(" - pilot_summary.csv")


if __name__ == "__main__":
    main()
