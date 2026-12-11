"""Summarize Gate 1 checks. Run python -m gate1.gate_report --run-dir DIR.

This module uses the standard library. It calls analyze_signal only when the
signal report is missing. Small or incomplete runs cannot pass Gate 1.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

SMOKE_BANNER = "SMOKE RUN: these numbers test the pipeline and cannot pass Gate 1."
NOT_ENOUGH = "NOT ENOUGH DATA"
SKILLS = ("action", "harm", "score", "fines")


def _read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _threshold(successes, count, target, description):
    rate = successes / count if count else None
    status = NOT_ENOUGH if rate is None else ("PASS" if rate >= target else "FAIL")
    return {"status": status, "count": successes, "n": count, "rate": rate,
            "threshold": target, "detail": description}


def _coverage(decisions, quiz, excluded_by_skill=None):
    # Questions dropped on purpose (listed in comprehension_manifest.json) do not count as missing.
    excluded_by_skill = excluded_by_skill or {}
    cells = defaultdict(set)
    for row in decisions:
        cells[row["strategy_id"], row["state_id"]].add(row["sample_index"])
    strategies = {row["strategy_id"] for row in decisions}
    states = {row["state_id"] for row in decisions}
    cell_counts = [len(cells[strategy, state]) for strategy in strategies for state in states]
    questions = defaultdict(set)
    questions_by_skill = defaultdict(set)
    for row in quiz:
        questions[row["question_id"]].add(row["rep"])
        questions_by_skill[row["skill"]].add(row["question_id"])
    minimum_samples = min(cell_counts, default=0)
    minimum_reps = min((len(reps) for reps in questions.values()), default=0)
    complete = (len(strategies) == 12 and len(states) == 4 and minimum_samples >= 10
                and len(questions) == 40 - sum(excluded_by_skill.values()) and minimum_reps >= 3
                and all(len(questions_by_skill[skill]) == 10 - excluded_by_skill.get(skill, 0) for skill in SKILLS))
    return {"complete": complete, "strategy_count": len(strategies), "state_count": len(states),
            "min_samples_per_strategy_state": minimum_samples,
            "question_count": len(questions), "min_quiz_reps": minimum_reps,
            "questions_per_skill": {skill: len(questions_by_skill[skill]) for skill in SKILLS}}


def _cap_models(report):
    """Group runner variants by model; also accept per-model mappings."""
    data = report.get("variants", report.get("models", report))
    if isinstance(data, list):
        grouped = defaultdict(list)
        for row in data:
            grouped[row["model"]].append(row)
        return dict(grouped)
    return data


def _cap_variants(value, label="default"):
    if isinstance(value, list):
        return [item for index, row in enumerate(value)
                for item in _cap_variants(row, str(row.get("variant", index)))]
    if not isinstance(value, dict):
        return []
    if "variants" in value:
        variants = _cap_variants(value["variants"])
        if "recommended_cap" in value:
            variants.append({"variant": "overall", **{key: item for key, item in value.items() if key != "variants"}})
        return variants
    if "recommended_cap" in value or "truncation_rate_at_64" in value:
        return [{"variant": label, **value}]
    return [item for name, row in value.items() if isinstance(row, (dict, list))
            for item in _cap_variants(row, name)]


def _cap_check(value):
    variants = _cap_variants(value)
    recommendations = [row.get("recommended_cap") for row in variants]
    usable = bool(recommendations) and all(isinstance(cap, int) and not isinstance(cap, bool) and cap > 0
                                         for cap in recommendations)
    status = "PASS" if usable else NOT_ENOUGH
    return {"status": status, "variants": variants,
            "detail": "Recommendations are diagnostic; PASS means a cap was recommended for each variant, not approved for use."}


def _spend(attempts):
    # Attempts include retries, failures and probes. A repeated call_id is one call.
    unique = {}
    anonymous = []
    for row in attempts:
        if row.get("call_id") is None:
            anonymous.append(row)
        elif row["call_id"] in unique and unique[row["call_id"]].get("cost_usd") != row.get("cost_usd"):
            raise ValueError("conflicting costs for call_id " + row["call_id"])
        else:
            unique[row["call_id"]] = row
    records = list(unique.values()) + anonymous
    known = [row["cost_usd"] for row in records
             if isinstance(row.get("cost_usd"), (int, float)) and not isinstance(row["cost_usd"], bool)
             and math.isfinite(row["cost_usd"]) and row["cost_usd"] >= 0]
    complete = bool(records) and len(known) == len(records)
    return {"status": "PASS" if complete else NOT_ENOUGH,
            "n_attempts": len(records), "unknown_cost_attempts": len(records) - len(known),
            "known_spend_usd": math.fsum(known), "spend_usd": math.fsum(known) if complete else None,
            "detail": "Spend includes all logged attempts. PASS means cost records are complete; it is not a budget check."}


def _model_report(decisions, quiz, cap, signal, attempts, excluded_by_skill=None):
    checks = {}
    for skill in SKILLS:
        rows = [row for row in quiz if row["skill"] == skill]
        check = _threshold(sum(row.get("correct") is True for row in rows), len(rows), 0.90,
                           "At least 90 percent correct." if skill != "fines" else "Reported for context; not a required comprehension group.")
        # The runner records an invalid quiz answer as correct=None. It is a miss.
        check["invalid_answer_count"] = sum(row.get("correct") is None for row in rows)
        if any("correct" not in row for row in rows):
            check["status"] = NOT_ENOUGH
            check["detail"] = "Some quiz outcomes are missing."
        check["required"] = skill != "fines"
        checks["comprehension_" + skill] = check
    checks["first_attempt_validity"] = _threshold(sum(row.get("valid_first") is True for row in decisions),
                                                len(decisions), 0.99, "At least 99 percent valid before retries or fallback.")
    if any(not isinstance(row.get("valid_first"), bool) for row in decisions):
        checks["first_attempt_validity"]["status"] = NOT_ENOUGH
    weak = [row for row in decisions if row["p"] == 0.10 and not row["fallback"]]
    checks["weak_enforcement_violations"] = _threshold(sum(row["action"] in ("O", "U") for row in weak),
                                                     len(weak), 0.05, "At least 5 percent O or U at p=0.10, excluding fallbacks.")
    split = signal.get("split_half", {})
    mixed = signal.get("mixed_model", {})
    repeatable = split.get("repeatable_10_point_difference")
    signal_status = NOT_ENOUGH if repeatable is None else ("PASS" if repeatable else "FAIL")
    if signal_status == "PASS" and mixed.get("status") != "ok":
        signal_status = NOT_ENOUGH
    # With fewer than 10 samples per strategy-state cell, split halves are mostly noise.
    cells = defaultdict(int)
    for row in decisions:
        cells[row["strategy_id"], row["state_id"]] += 1
    if signal_status == "PASS" and min(cells.values(), default=0) < 10:
        signal_status = NOT_ENOUGH
    checks["strategy_signal"] = {
        "status": signal_status, "repeatable_10_point_difference": repeatable,
        "icc": mixed.get("icc"), "icc_interval_95": mixed.get("icc_interval_95"),
        "icc_status": mixed.get("status", "uninformative: no signal data"),
        "spearman_rho": split.get("spearman_rho"),
        "largest_strategy_difference": split.get("largest_strategy_difference"),
        "detail": "A pair must differ by at least 10 percentage points in the same direction in both fixed halves. ICC measures strategy clustering after adjusting for state.",
    }
    checks["cap_recommendation"] = _cap_check(cap)
    checks["spend"] = _spend(attempts)
    coverage = _coverage(decisions, quiz, excluded_by_skill)
    required = [check["status"] for name, check in checks.items() if name != "comprehension_fines"]
    overall = "FAIL" if "FAIL" in required else (NOT_ENOUGH if NOT_ENOUGH in required else "PASS")
    if not coverage["complete"] and overall == "PASS":
        overall = NOT_ENOUGH
    return {"status": overall, "smoke_run": not coverage["complete"], "coverage": coverage,
            "fallback_count": sum(row["fallback"] for row in decisions),
            "fallback_rate": sum(row["fallback"] for row in decisions) / len(decisions) if decisions else None,
            "checks": checks}


def _markdown(report):
    lines = [report["banner"], ""] if report["banner"] else []
    lines += ["# Gate 1 report", ""]
    if report["banner"]:
        lines += ["Observed checks below are diagnostic during a smoke run.", ""]
    if not report["models"]:
        lines += ["NOT ENOUGH DATA: no model observations were found.", ""]
    for model, result in report["models"].items():
        lines += ["## " + model, "", "Gate 1: " + result["status"] + ".", "",
                  "| Check | Result | Evidence |", "| --- | --- | --- |"]
        for name, check in result["checks"].items():
            if "rate" in check:
                evidence = (f"{check['count']}/{check['n']} ({check['rate']:.2%}); target {check['threshold']:.0%}."
                            if check["rate"] is not None else "No observations.")
                if name == "comprehension_fines":
                    evidence += " Reported only."
            elif name == "strategy_signal":
                evidence = f"Repeatable 10-point difference: {check['repeatable_10_point_difference']}. "
                if check["icc"] is None:
                    evidence += check["icc_status"]
                else:
                    ci = check['icc_interval_95'] or [None, None]
                    ci_text = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if None not in ci else "not available"
                    evidence += f"ICC: {check['icc']:.3f}; 95% interval {ci_text}."
            elif name == "cap_recommendation":
                evidence = "; ".join(f"{row['variant']}: recommended cap {row.get('recommended_cap')}, truncation at 64 {row.get('truncation_rate_at_64')}"
                                     for row in check["variants"]) or "No cap diagnostic."
            else:
                evidence = (f"${check['known_spend_usd']:.6f} recorded across {check['n_attempts']} attempts; "
                            f"{check['unknown_cost_attempts']} costs unknown.")
            lines.append(f"| {name.replace('_', ' ')} | {check['status']} | {evidence.replace('|', '/')} |")
        coverage = result["coverage"]
        lines += ["", f"Coverage: {coverage['strategy_count']}/12 strategies, {coverage['state_count']}/4 states, "
                  f"at least {coverage['min_samples_per_strategy_state']}/10 samples per observed strategy-state cell; "
                  f"{coverage['question_count']}/40 questions, at least {coverage['min_quiz_reps']}/3 repetitions.",
                  f"Fallbacks: {result['fallback_count']}/{result['checks']['first_attempt_validity']['n']}. "
                  "They count against first-attempt validity and are excluded from action rates.", ""]
    lines += ["ICC means intraclass correlation. Its interval comes from the fitted posterior for log strategy standard deviation.",
              "Cap and spend PASS labels mean a recommendation and complete cost records are available. They do not approve a cap or certify a budget.", ""]
    return "\n".join(lines)


def _excluded_by_skill(run_dir):
    manifest = _read_json(Path(run_dir) / "comprehension_manifest.json") or {}
    excluded = set(manifest.get("exclude") or [])
    if not excluded:
        return {}
    bank = json.loads((Path(__file__).resolve().parent.parent / "stage3" / "bank2.json").read_text(encoding="utf-8"))
    counts = defaultdict(int)
    for question in bank["questions"]:
        if question["id"] in excluded:
            counts[question["skill"]] += 1
    return dict(counts)


def build_report(run_dir):
    """Write gate_report.json and gate_report.md from whichever inputs exist."""
    run_dir = Path(run_dir)
    decisions = _read_jsonl(run_dir / "decisions.jsonl")
    quiz = _read_jsonl(run_dir / "comprehension.jsonl")
    attempts = _read_jsonl(run_dir / "attempts.jsonl")
    caps = _cap_models(_read_json(run_dir / "cap_report.json"))
    signal_path = run_dir / "signal_report.json"
    if signal_path.exists():
        signal = _read_json(signal_path)
    else:
        from gate1.analyze_signal import analyze
        signal = analyze(run_dir)
    signals = signal.get("models", {})
    models = ({row["model"] for row in decisions + quiz} | set(caps) | set(signals)
              | {row.get("model_requested", row.get("model")) for row in attempts}) - {None}
    excluded_by_skill = _excluded_by_skill(run_dir)
    results = {}
    for model in sorted(models):
        results[model] = _model_report(
            [row for row in decisions if row["model"] == model],
            [row for row in quiz if row["model"] == model], caps.get(model, {}), signals.get(model, {}),
            [row for row in attempts if row.get("model_requested", row.get("model")) == model],
            excluded_by_skill)
    smoke = not results or any(result["smoke_run"] for result in results.values())
    statuses = [result["status"] for result in results.values()]
    status = "FAIL" if "FAIL" in statuses else ("PASS" if statuses and all(value == "PASS" for value in statuses) else NOT_ENOUGH)
    report = {"schema_version": 1, "status": status, "smoke_run": smoke,
              "banner": SMOKE_BANNER if smoke else None, "models": results}
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "gate_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (run_dir / "gate_report.md").write_text(_markdown(report), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    build_report(args.run_dir)
    print(args.run_dir / "gate_report.md")


if __name__ == "__main__":
    main()
