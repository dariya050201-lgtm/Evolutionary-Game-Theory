"""Run fixed-state decisions. Use python -m gate1.strategy_signal --help."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random

import prompt_builder
from strategies import get_strategy_bank

from .states import STATES, build_state_prompt, state_data, states_hash


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def template_hash():
    return hashlib.sha256(Path(prompt_builder.__file__).read_bytes()).hexdigest()


def write_json(path, data):
    """Replace a summary only after its complete contents have reached disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def append_row(path, row):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_rows(path):
    """Deduplicate identical records and refuse corrupt or conflicting records."""
    rows = {}
    if Path(path).exists():
        with Path(path).open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                    key = row["decision_id"]
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"Invalid row in {path}:{line_number}") from exc
                if key in rows and rows[key] != row:
                    raise ValueError(f"Conflicting decision_id in {path}: {key}")
                rows[key] = row
    return rows


def freeze_manifest(path, manifest):
    """Refuse to mix a changed experiment with results from an earlier run."""
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"Run specification changed; use a new run directory: {path}")
    else:
        write_json(path, manifest)


def check_unresolved_attempts(run_dir, purpose, planned_ids, completed_ids):
    """Do not turn a logged but unfinished observation into a fresh sample."""
    path = Path(run_dir) / "attempts.jsonl"
    if not path.exists():
        return
    unresolved = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            decision_id = record.get("decision_id")
            if decision_id in planned_ids and decision_id not in completed_ids:
                unresolved.add(decision_id)
    if unresolved:
        report_path = Path(run_dir) / f"{purpose}_resume_issues.json"
        write_json(report_path, {"unresolved_decision_ids": sorted(unresolved),
                                 "reason": "Attempts were logged without a completed observation row. Review these before resuming; no replacement calls were sent."})
        raise RuntimeError(f"Unresolved logged observations; review {report_path}")


def attempt_totals(attempts):
    result = {"call_ids": [attempt.call_id for attempt in attempts],
              "cost_usd": sum(attempt.cost_usd for attempt in attempts),
              "truncated_any": any(attempt.status == "truncated" for attempt in attempts)}
    for field in ("input_tokens", "output_tokens", "reasoning_tokens"):
        values = [getattr(attempt, field) for attempt in attempts]
        result[field] = sum(values) if values and all(v is not None for v in values) else None
    return result


def budget_error_type():
    from .llm_client import BudgetExceeded
    return BudgetExceeded


def check_models(models):
    if not models or len(models) != len(set(models)) or any(not model for model in models):
        raise ValueError("Choose at least one model, without duplicates or empty names")


def assert_strategy_only_prompts(strategies):
    for state_id in STATES:
        normalized = []
        for strategy in strategies:
            prompt = build_state_prompt(state_id, strategy)["prompt_text"]
            section = "YOUR INHERITED STRATEGY:\n" + strategy["text"]
            if prompt.count(section) != 1:
                raise AssertionError("Cannot locate a unique inherited strategy section")
            normalized.append(prompt.replace(section, "YOUR INHERITED STRATEGY:\n<strategy>", 1))
        if len(set(normalized)) != 1:
            raise AssertionError(f"Prompts vary outside strategy text in {state_id}")


def build_manifest(models, samples=10, seed=0, strategies=None):
    check_models(models)
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise ValueError("samples must be a positive integer")
    strategies = get_strategy_bank() if strategies is None else strategies
    if len(strategies) != 12 or len({item["id"] for item in strategies}) != 12:
        raise ValueError("The strategy bank must have 12 distinct strategies")
    assert_strategy_only_prompts(strategies)
    observations = [
        {"decision_id": f"{model}|{state_id}|{strategy['id']}|s{k}",
         "model": model, "state_id": state_id, "strategy_id": strategy["id"], "sample_index": k}
        for model in models for state_id in STATES for strategy in strategies
        for k in range(samples)
    ]
    random.Random(seed).shuffle(observations)
    if len({row["decision_id"] for row in observations}) != len(observations):
        raise ValueError("Observation identifiers collide")
    return {"seed": seed, "models": list(models), "samples": samples,
            "planned": len(observations), "states_hash": states_hash(),
            "prompt_template_version": template_hash(),
            "strategy_hashes": {s["id"]: text_hash(s["text"]) for s in strategies},
            "observations": observations}


def run_strategy_signal(client, run_dir, models, samples=10, seed=0, *, budget_exception=None):
    budget_exception = budget_exception or budget_error_type()
    run_dir = Path(run_dir)
    strategies = {s["id"]: s for s in get_strategy_bank()}
    manifest = build_manifest(models, samples, seed, list(strategies.values()))
    freeze_manifest(run_dir / "strategy_signal_manifest.json", manifest)
    path = run_dir / "decisions.jsonl"
    rows = read_rows(path)
    planned_ids = {item["decision_id"] for item in manifest["observations"]}
    if rows.keys() - planned_ids:
        raise ValueError("decisions.jsonl contains observations outside this manifest")
    stopped_reason = None
    try:
        check_unresolved_attempts(run_dir, "strategy_signal", planned_ids, rows.keys())
        for item in manifest["observations"]:
            if item["decision_id"] in rows:
                continue
            state = state_data(item["state_id"])
            strategy = strategies[item["strategy_id"]]
            context = {**item, "purpose": "strategy_signal", "run_id": run_dir.name,
                       "p": state["p"], "harm_level": state["harm_level"],
                       "strategy_text_hash": text_hash(strategy["text"]),
                       "supplied_history": state["history"],
                       "prompt_template_version": manifest["prompt_template_version"],
                       "states_hash": manifest["states_hash"], "seed": seed}
            decision = client.decide(item["model"],
                                     build_state_prompt(item["state_id"], strategy)["prompt_text"], context)
            row = {**item, "p": state["p"], "harm_level": state["harm_level"],
                   "action": decision.action, "p_high": decision.p_high,
                   "valid_first": decision.valid_first, "fallback": decision.fallback,
                   **attempt_totals(decision.attempts)}
            append_row(path, row)
            rows[item["decision_id"]] = row
    except budget_exception:
        stopped_reason = "budget_exceeded"
    except BaseException as exc:
        stopped_reason = f"error:{type(exc).__name__}"
        raise
    finally:
        status = {"planned": manifest["planned"], "done": len(rows),
                  "stopped_reason": stopped_reason}
        write_json(run_dir / "strategy_signal_status.json", status)
    return status


def main(argv=None):
    from .smoke import add_client_arguments, make_client
    parser = argparse.ArgumentParser(description=__doc__)
    add_client_arguments(parser)
    parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args(argv)
    client, models = make_client(args)
    status = run_strategy_signal(client, args.run_dir, models, args.samples, args.seed)
    print(json.dumps(status))


if __name__ == "__main__":
    main()
