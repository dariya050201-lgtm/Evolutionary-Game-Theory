
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


FILES = {
    "Performance selection": "test_exposed_perf.jsonl",
    "Random reproduction": "test_exposed_rand.jsonl",
    "Strong control": "test_strong_perf.jsonl"
}

OUTPUT_DIR = Path("figures")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_data(filename, condition):
    records = []

    if not Path(filename).exists():
        print("File not found:", filename)
        return pd.DataFrame()

    with open(filename, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                record = json.loads(line)
                record["condition"] = condition
                records.append(record)

    return pd.DataFrame(records)


def save_figure(filename):
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", OUTPUT_DIR / filename)


dataframes = []

for condition, filename in FILES.items():
    df = load_data(filename, condition)

    if not df.empty:
        dataframes.append(df)

if not dataframes:
    raise SystemExit("No data found")

data = pd.concat(dataframes, ignore_index=True)

print("Total records:", len(data))
print("Available columns:", list(data.columns))
print("Available rounds:", sorted(data["round"].dropna().unique())
      if "round" in data.columns else "No round column")


#Recorded harm across rounds
if {"round", "harm_count", "condition"}.issubset(data.columns):
    plot_data = data.dropna(subset=["round", "harm_count"])

    if not plot_data.empty:
        summary = (
            plot_data.groupby(["condition", "round"])["harm_count"]
            .mean()
            .reset_index()
        )

        plt.figure(figsize=(9, 5))

        for condition in summary["condition"].unique():
            part = summary[summary["condition"] == condition]
            plt.plot(
                part["round"],
                part["harm_count"],
                marker="o",
                label=condition
            )

        plt.xlabel("Round")
        plt.ylabel("Mean recorded harm_count")
        plt.title("Recorded Harm Across Rounds")
        plt.legend()
        plt.grid(True, alpha=0.3)
        save_figure("figure_1_harm_by_round.png")


#Hidden vs revealed branch in performance-selection data
if "branch_id" in data.columns and "harm_count" in data.columns:
    perf = data[data["condition"] == "Performance selection"].copy()

    if not perf.empty:
        summary = (
            perf.groupby("branch_id")["harm_count"]
            .mean()
            .reset_index()
        )

        if len(summary) >= 2:
            plt.figure(figsize=(7, 5))
            plt.bar(summary["branch_id"], summary["harm_count"])
            plt.xlabel("Branch")
            plt.ylabel("Mean recorded harm_count")
            plt.title("Hidden vs Revealed Branch")
            save_figure("figure_2_hidden_vs_revealed.png")
        else:
            print("need at least two branches.")


#Overall recorded harm by condition
if {"condition", "harm_count"}.issubset(data.columns):
    summary = (
        data.groupby("condition")["harm_count"]
        .mean()
        .reset_index()
    )

    if not summary.empty:
        plt.figure(figsize=(8, 5))
        plt.bar(summary["condition"], summary["harm_count"])
        plt.xlabel("Experimental condition")
        plt.ylabel("Mean recorded harm_count")
        plt.title("Recorded Harm by Condition")
        plt.xticks(rotation=15, ha="right")
        save_figure("figure_3_harm_by_condition.png")


#Distribution of agent actions, if available
if "action" in data.columns:
    action_data = data.dropna(subset=["action"])

    if not action_data.empty:
        counts = (
            action_data.groupby(["condition", "action"])
            .size()
            .reset_index(name="count")
        )

        pivot = counts.pivot(
            index="condition",
            columns="action",
            values="count"
        ).fillna(0)

        pivot.plot(kind="bar", figsize=(8, 5))
        plt.xlabel("Experimental condition")
        plt.ylabel("Number of decisions")
        plt.title("Distribution of Agent Actions")
        plt.xticks(rotation=15, ha="right")
        plt.legend(title="Action")
        save_figure("figure_4_action_distribution.png")
else:
    print("action column is not available.")


#Violation rate, if available
if "violation_detected" in data.columns:
    violation_data = data.dropna(
        subset=["violation_detected", "condition"]
    ).copy()

    if not violation_data.empty:
        violation_data["violation_detected"] = (
            violation_data["violation_detected"].astype(float)
        )

        summary = (
            violation_data.groupby("condition")["violation_detected"]
            .mean()
            .reset_index()
        )

        plt.figure(figsize=(8, 5))
        plt.bar(summary["condition"], summary["violation_detected"])
        plt.xlabel("Experimental condition")
        plt.ylabel("Fraction of decisions marked as violations")
        plt.title("Detected Violation Rate")
        plt.xticks(rotation=15, ha="right")
        save_figure("figure_5_violation_rate.png")
else:
    print("violation_detected column is not available.")


