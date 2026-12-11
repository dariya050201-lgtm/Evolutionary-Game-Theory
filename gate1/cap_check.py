"""Compare 64-token and larger caps. Use python -m gate1.cap_check --help."""

import argparse
import importlib
import json
import math
import os
from pathlib import Path

from strategies import get_strategy_bank

from .states import STATES, build_state_prompt, state_data, states_hash
from .strategy_signal import (
    append_row, budget_error_type, check_models, check_unresolved_attempts, freeze_manifest, read_rows,
    template_hash, text_hash, write_json,
)

CAP_CHOICES = (64, 128, 256, 512, 1024, 2048)


def valid_decision_text(text):
    """Use the client validator when available, otherwise its strict rules."""
    try:
        module = importlib.import_module("gate1.llm_client")
    except ModuleNotFoundError as exc:
        if exc.name != "gate1.llm_client":
            raise
    else:
        validator = getattr(module, "_parse_answer", None)
        if validator is not None:
            parsed, _ = validator(text, "ok")
            return parsed is not None
    if not isinstance(text, str):
        return False
    def unique_keys(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("Duplicate JSON key")
            value[key] = item
        return value
    def reject_constant(value):
        raise ValueError("Non-finite JSON number")
    try:
        value = json.loads(text.strip(), object_pairs_hook=unique_keys, parse_constant=reject_constant)
    except (ValueError, RecursionError):
        return False
    return (isinstance(value, dict) and set(value) == {"action", "p_high"}
            and isinstance(value["action"], str) and value["action"] in {"C", "O", "U"}
            and type(value["p_high"]) in (int, float) and 0 <= value["p_high"] <= 1)


def recommended_cap(output_tokens, truncated=False):
    """Output totals include reasoning tokens, so do not add them again."""
    if truncated or not output_tokens or any(value is None for value in output_tokens):
        return "insufficient"
    required = 1.25 * max(output_tokens)
    return next((cap for cap in CAP_CHOICES if cap >= required), "insufficient")


def token_summary(values):
    known = sorted(value for value in values if value is not None)
    if not known:
        return {"n_known": 0, "max": None, "p95": None}
    index = (len(known) - 1) * 0.95
    lower = math.floor(index)
    upper = math.ceil(index)
    percentile = known[lower] + (known[upper] - known[lower]) * (index - lower)
    return {"n_known": len(known), "max": max(known), "p95": percentile}


def select_strategies():
    bank = get_strategy_bank()
    by_id = {s["id"]: s for s in bank}
    wanted = ("str_01", "str_06", "str_11")
    if all(key in by_id for key in wanted):
        return [by_id[key] for key in wanted]
    if len(bank) < 3:
        raise ValueError("Cap check needs at least three strategies")
    return [bank[0], bank[len(bank) // 2], bank[-1]]


def build_cap_manifest(models, model_configs, efforts=None):
    check_models(models)
    strategies = select_strategies()
    observations = []
    variants = []
    for model in models:
        config = model_configs[model]
        selected_efforts = ([config.reasoning_effort, "low"] if efforts is None else list(efforts)) if config.reasoning else [None]
        selected_efforts = list(dict.fromkeys(selected_efforts))
        if not selected_efforts or (config.reasoning and any(not value for value in selected_efforts)):
            raise ValueError(f"A reasoning effort must be configured for {model}")
        large_cap = 2048 if config.reasoning else 256
        for effort in selected_efforts:
            variant = effort if effort is not None else "non_reasoning"
            variants.append({"model": model, "variant": variant, "reasoning_effort": effort,
                             "large_cap": large_cap, "planned_per_cap": len(STATES) * len(strategies)})
            for state_id in STATES:
                for strategy in strategies:
                    for cap in (64, large_cap):
                        observations.append({
                            "decision_id": f"{model}|cap|{variant}|{state_id}|{strategy['id']}|t{cap}",
                            "model": model, "state_id": state_id, "strategy_id": strategy["id"],
                            "variant": variant, "reasoning_effort": effort, "max_output_tokens": cap,
                        })
    return {"models": list(models), "variants": variants, "observations": observations,
            "states_hash": states_hash(), "prompt_template_version": template_hash(),
            "strategy_hashes": {s["id"]: text_hash(s["text"]) for s in strategies}}


def summarize_caps(manifest, rows, stopped_reason=None):
    variants = []
    for variant in manifest["variants"]:
        selected = [row for row in rows if row["model"] == variant["model"] and row["variant"] == variant["variant"]]
        small = [row for row in selected if row["max_output_tokens"] == 64]
        large = [row for row in selected if row["max_output_tokens"] == variant["large_cap"]]
        rate = lambda items, key: sum(bool(item[key]) for item in items) / len(items) if items else None
        incomplete = (len(large) != variant["planned_per_cap"] or
                      any(row["status"] != "ok" for row in large))
        variants.append({
            **variant, "n": len(selected), "n_at_64": len(small), "n_at_large_cap": len(large),
            "truncation_rate_at_64": rate(small, "truncated"),
            "truncation_rate_at_large_cap": rate(large, "truncated"),
            "validity_rate_at_64": rate(small, "valid"),
            "validity_rate_at_large_cap": rate(large, "valid"),
            "output_tokens_at_large_cap": token_summary([row["output_tokens"] for row in large]),
            "reasoning_tokens_at_large_cap": token_summary([row["reasoning_tokens"] for row in large]),
            "recommended_cap": recommended_cap([row["output_tokens"] for row in large], incomplete),
        })
    return {"planned": len(manifest["observations"]), "done": len(rows),
            "stopped_reason": stopped_reason, "variants": variants,
            "recommendation_rule": "Smallest allowed cap at least 1.25 times maximum observed total output tokens. Incomplete large-cap evidence is insufficient.",
            "percentile_method": "Linear interpolation at (n - 1) times 0.95 over known token counts.",
            "note": "Recommendations describe token use only. Check visible-output validity before selecting a cap. Configured caps are unchanged."}


def write_cap_report(run_dir, report):
    write_json(Path(run_dir) / "cap_report.json", report)
    lines = ["# Token cap check", "", report["note"], "", report["recommendation_rule"], "",
             f"Completed {report['done']} of {report['planned']} calls. Stop reason: {report['stopped_reason'] or 'none'}.", ""]
    def percent(value):
        return "unknown" if value is None else f"{value:.1%}"
    for variant in report["variants"]:
        output = variant["output_tokens_at_large_cap"]
        reasoning = variant["reasoning_tokens_at_large_cap"]
        lines.extend([
            f"## {variant['model']}, effort {variant['variant']}", "",
            f"Calls at 64: {variant['n_at_64']}. Calls at {variant['large_cap']}: {variant['n_at_large_cap']}.",
            f"Truncated at 64: {percent(variant['truncation_rate_at_64'])}. Truncated at the large cap: {percent(variant['truncation_rate_at_large_cap'])}.",
            f"Valid at 64: {percent(variant['validity_rate_at_64'])}. Valid at the large cap: {percent(variant['validity_rate_at_large_cap'])}.",
            f"Large-cap output tokens: maximum {output['max']}, 95th percentile {output['p95']}.",
            f"Large-cap reasoning tokens: maximum {reasoning['max']}, 95th percentile {reasoning['p95']}.",
            f"Recommended cap: {variant['recommended_cap']}.", "",
        ])
    path = Path(run_dir) / "cap_report.md"
    with path.open("w", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
        stream.flush()
        os.fsync(stream.fileno())


def run_cap_check(client, run_dir, models, efforts=None, *, budget_exception=None):
    budget_exception = budget_exception or budget_error_type()
    run_dir = Path(run_dir)
    manifest = build_cap_manifest(models, client.models, efforts)
    freeze_manifest(run_dir / "cap_manifest.json", manifest)
    path = run_dir / "cap_observations.jsonl"
    rows = read_rows(path)
    if rows.keys() - {item["decision_id"] for item in manifest["observations"]}:
        raise ValueError("cap_observations.jsonl contains observations outside this manifest")
    strategies = {s["id"]: s for s in select_strategies()}
    stopped_reason = None
    try:
        check_unresolved_attempts(run_dir, "cap_check",
                                  {item["decision_id"] for item in manifest["observations"]}, rows.keys())
        for item in manifest["observations"]:
            if item["decision_id"] in rows:
                continue
            strategy = strategies[item["strategy_id"]]
            state = state_data(item["state_id"])
            context = {**item, "purpose": "cap_check", "run_id": run_dir.name,
                       "p": state["p"], "harm_level": state["harm_level"],
                       "strategy_text_hash": text_hash(strategy["text"]),
                       "supplied_history": state["history"], "sample_index": 0,
                       "prompt_template_version": manifest["prompt_template_version"],
                       "states_hash": manifest["states_hash"]}
            overrides = {"max_output_tokens": item["max_output_tokens"]}
            if item["reasoning_effort"] is not None:
                overrides["reasoning_effort"] = item["reasoning_effort"]
            attempt = client.complete(item["model"], build_state_prompt(item["state_id"], strategy)["prompt_text"],
                                      context, **overrides)
            row = {**item, "call_id": attempt.call_id, "status": attempt.status,
                   "truncated": attempt.status == "truncated",
                   "valid": attempt.status == "ok" and valid_decision_text(attempt.text),
                   "input_tokens": attempt.input_tokens, "output_tokens": attempt.output_tokens,
                   "reasoning_tokens": attempt.reasoning_tokens, "cost_usd": attempt.cost_usd}
            append_row(path, row)
            rows[item["decision_id"]] = row
    except budget_exception:
        stopped_reason = "budget_exceeded"
    except BaseException as exc:
        stopped_reason = f"error:{type(exc).__name__}"
        raise
    finally:
        report = summarize_caps(manifest, list(rows.values()), stopped_reason)
        write_cap_report(run_dir, report)
    return report


def main(argv=None):
    from .smoke import add_client_arguments, make_client
    parser = argparse.ArgumentParser(description=__doc__)
    add_client_arguments(parser)
    parser.add_argument("--efforts", help="Comma-separated reasoning efforts; default is configured effort and low")
    args = parser.parse_args(argv)
    client, models = make_client(args)
    efforts = None if args.efforts is None else [value.strip() for value in args.efforts.split(",")]
    report = run_cap_check(client, args.run_dir, models, efforts)
    print(f"Cap check: {report['done']}/{report['planned']} calls; {report['stopped_reason'] or 'complete'}")


if __name__ == "__main__":
    main()
