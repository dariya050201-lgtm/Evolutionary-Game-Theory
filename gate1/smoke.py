"""Run the capped pilot with one shared budget. Use python -m gate1.smoke --help."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import random
import re

from .cap_check import run_cap_check
from .comprehension import BANK_PATH, run_comprehension
from .strategy_signal import check_models, freeze_manifest, run_strategy_signal, text_hash, write_json


def add_client_arguments(parser, *, default_run_dir=None):
    parser.add_argument("--run-dir", required=default_run_dir is None, default=default_run_dir)
    parser.add_argument("--models", help="Comma-separated model names; default is every configured model")
    parser.add_argument("--budget", type=float, default=10)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=0)


def make_dry_transport(seed=0, start_index=0):
    """Script seeded valid replies through the client lane's offline transport."""
    from .fake_transport import FakeTransport, make_fake_chat_body, make_fake_responses_body

    class SeededTransport:
        def __init__(self):
            self.script = FakeTransport([])

        def send(self, url, body):
            prompt = body["input"] if "input" in body else body["messages"][0]["content"]
            identity = json.dumps([seed, start_index + len(self.script.requests), body], sort_keys=True)
            rng = random.Random(int(text_hash(identity), 16))
            if '{"answer":' in prompt:
                labels = re.findall(r"^(\d+)\. ", prompt, re.MULTILINE)
                text = json.dumps({"answer": rng.choice(labels)})
            else:
                text = json.dumps({"action": rng.choice(["C", "O", "U"]), "p_high": round(rng.random(), 3)})
            kwargs = {"model": body["model"], "response_id": f"fake-{len(self.script.requests) + 1}"}
            if "input" in body:
                reply = make_fake_responses_body(text, reasoning_summary="Synthetic offline summary.", **kwargs)
            else:
                reply = make_fake_chat_body(text, **kwargs)
            self.script.replies.append(reply)
            return self.script.send(url, body)

    return SeededTransport()


def make_client(args):
    from .llm_client import Gate1Client, load_models
    configs = load_models()
    models = list(configs) if args.models is None else [value.strip() for value in args.models.split(",")]
    check_models(models)
    unknown = set(models) - configs.keys()
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")
    freeze_manifest(Path(args.run_dir) / "runner_client_config.json", {
        "dry_run": args.dry_run, "seed": args.seed,
        "models": {name: asdict(configs[name]) for name in models},
    })
    transport = make_dry_transport(args.seed, calls_done(args.run_dir)) if args.dry_run else None
    # Only selected models belong in this run's configuration and cost ledger.
    client = Gate1Client(args.run_dir, {name: configs[name] for name in models}, args.budget, transport=transport)
    return client, models


def calls_done(run_dir):
    path = Path(run_dir) / "attempts.jsonl"
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as stream:
        return sum(1 for line in stream if line.strip())


def optional_gate_report(run_dir):
    try:
        module = importlib.import_module("gate1.gate_report")
    except ModuleNotFoundError as exc:
        if exc.name != "gate1.gate_report":
            raise
        return None
    # A resumed run may have more decisions than a cached signal report.
    if (Path(run_dir) / "signal_report.json").exists():
        importlib.import_module("gate1.analyze_signal").analyze(run_dir)
    return module.build_report(run_dir)


def run_smoke(client, run_dir, models, *, skip_cap_check=False, seed=0, efforts=None,
              exclude=(), bank_path=BANK_PATH, budget_exception=None):
    from .strategy_signal import budget_error_type
    budget_exception = budget_exception or budget_error_type()
    run_dir = Path(run_dir)
    steps = []
    if not skip_cap_check:
        steps.append(("cap_check", lambda: run_cap_check(client, run_dir, models, efforts,
                                                       budget_exception=budget_exception)))
    steps.extend([
        ("comprehension", lambda: run_comprehension(client, run_dir, models, reps=1, exclude=exclude,
                                                  bank_path=bank_path,
                                                  budget_exception=budget_exception)),
        ("strategy_signal", lambda: run_strategy_signal(client, run_dir, models, samples=2, seed=seed,
                                                       budget_exception=budget_exception)),
    ])
    status = {"steps": {}, "stopped_reason": None, "skip_cap_check": skip_cap_check}
    try:
        for name, run in steps:
            print(f"Starting {name}: calls done={calls_done(run_dir)}, spend=${client.spent_usd:.6f}", flush=True)
            result = run()
            status["steps"][name] = {key: result[key] for key in ("planned", "done", "stopped_reason")}
            print(f"Finished {name}: calls done={calls_done(run_dir)}, spend=${client.spent_usd:.6f}", flush=True)
            if result["stopped_reason"]:
                status["stopped_reason"] = result["stopped_reason"]
                break
    except budget_exception:
        status["stopped_reason"] = "budget_exceeded"
    except BaseException as exc:
        status["stopped_reason"] = f"error:{type(exc).__name__}"
        raise
    finally:
        status["calls_done"] = calls_done(run_dir)
        status["spent_usd"] = client.spent_usd
        write_json(run_dir / "smoke_status.json", status)
        report = optional_gate_report(run_dir)
        status["gate_report_written"] = report is not None
        write_json(run_dir / "smoke_status.json", status)
        print(f"Smoke stopped={status['stopped_reason'] or 'complete'}: calls done={status['calls_done']}, spend=${client.spent_usd:.6f}", flush=True)
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    default_dir = "logs/gate1_smoke_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    add_client_arguments(parser, default_run_dir=default_dir)
    parser.add_argument("--skip-cap-check", action="store_true")
    parser.add_argument("--efforts", help="Comma-separated reasoning efforts for the cap check")
    parser.add_argument("--exclude", default="", help="Comma-separated quiz question ids to omit explicitly")
    parser.add_argument("--bank", type=Path, default=BANK_PATH, help="Quiz bank JSON path (default: stage4/bank3.json, the frozen v3 quiz)")
    args = parser.parse_args(argv)
    client, models = make_client(args)
    efforts = None if args.efforts is None else [value.strip() for value in args.efforts.split(",")]
    run_smoke(client, args.run_dir, models, skip_cap_check=args.skip_cap_check, seed=args.seed,
              efforts=efforts, exclude=[value.strip() for value in args.exclude.split(",") if value.strip()],
              bank_path=args.bank)


if __name__ == "__main__":
    main()
