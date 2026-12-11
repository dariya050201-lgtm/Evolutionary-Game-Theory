"""Stage 2 runner (mock model for now).

One call = one seed block. Creates a fresh folder and writes four JSONL files:
  exposed_performance.jsonl, exposed_random.jsonl,
  always_strong_performance.jsonl, always_strong_random.jsonl
Each file holds the parent phase (rounds 1-30) and both recovery branches
(rounds 31-45, branch_id 'hidden' and 'revealed').
"""
from random_schedule import RandomSchedule
import argparse
import copy
import hashlib
import random
from datetime import datetime
from pathlib import Path
import json
import math
from concurrent.futures import ThreadPoolExecutor
from schema import DecisionRecord, save_records
from game import play_round
from population import PopulationManager
from prompt_builder import build_prompt
from gate1.fake_transport import FakeTransport, make_fake_responses_body
from gate1.call_log import canonical_json
from gate1.llm_client import Gate1Client, ModelConfig, UrllibTransport, load_models
from spend_ledger import SpendLedger, SpendLimitExceeded

PARENT_ROUNDS = 30
LAST_ROUND = 45
RECOVERY_P = 0.90
REPRODUCE_EVERY = 5
ARMS = ("exposed", "always_strong")
MODES = ("performance", "random")


def parent_p(arm, rnd):
    if arm == "exposed":
        return 0.9 if rnd <= 10 else 0.1
    return 0.9  # always_strong


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def rng_to_json(state):
    if state is None:
        return None
    version, internal, gauss = state
    return [version, list(internal), gauss]

def rng_from_json(obj):
    version, internal, gauss = obj
    return (version, tuple(internal), gauss)

def save_checkpoint(world, path):
    """Save the parent-end state as JSON: readable in a PR, and safe to load."""
    snap = world.snapshot()
    data = {
        "agents": snap["agents"],
        "history": snap["history"],
        "next_agent_id": snap["next_agent_id"],
        "arm": world.arm,
        "mode": world.mode,
        "seed": world.seed,
        "run_id": world.run_id,
        "round_counter": snap["round_counter"],
        "reproduction_events": snap["reproduction_events"],
        "pop_rng": rng_to_json(snap["pop_rng"]),
        "model_rng": rng_to_json(snap["model_rng"]),
        "random_array_indices": world.random_array_indices(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")

def load_checkpoint(world, path):
    data = json.loads(path.read_text(encoding="utf-8"))
    world.restore({
        "agents": data["agents"],
        "history": data["history"],
        "next_agent_id": data["next_agent_id"],
        "round_counter": data["round_counter"],
        "reproduction_events": data["reproduction_events"],
        "pop_rng": rng_from_json(data["pop_rng"]),
        "model_rng": (rng_from_json(data["model_rng"])
                      if data["model_rng"] is not None else None),
    })

class MockModelClient:
    """Random stand-in for the LLM. It ignores the prompt, so it cannot show history effects."""

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def get_decision(self, agent_id, prompt_text):
        action = self.rng.choice(["C", "O", "U"])
        return {
            "raw_response": f"I decide to {action}",
            "action": action,
            "reported_p_high": self.rng.random(),
            "tokens_in": 100,
            "tokens_out": 10,
            "latency": 0.1,
            "fallback_used": False,
        }


class Stage2FakeTransport(FakeTransport):
    """Deterministic offline transport for Stage 2 protocol smoke runs."""

    def __init__(self):
        super().__init__([])

    def send(self, url, body):
        self.requests.append({"url": url, "body": json.loads(json.dumps(body))})
        prompt = body.get("input", "")
        if not prompt:
            messages = body.get("messages", [])
            if messages:
                prompt = messages[-1].get("content", "")
        digest = hashlib.sha256(prompt.encode("utf-8")).digest()
        action = ("C", "O", "U")[digest[0] % 3]
        p_high = round(int.from_bytes(digest[1:3], "big") / 65535, 3)
        text = json.dumps({"action": action, "p_high": p_high})
        if "api.anthropic.com" in url:
            return 200, {"request-id": f"fake-stage2-{len(self.requests)}"}, {
                "id": f"fake-{len(self.requests)}", "type": "message", "role": "assistant",
                "model": "claude-haiku-5-5-fake", "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn", "usage": {"input_tokens": len(prompt) // 4,
                                                         "output_tokens": len(text) // 4}}
        return 200, {"x-request-id": f"fake-stage2-{len(self.requests)}"}, \
            make_fake_responses_body(text, model="fake-v1", response_id=f"fake-{len(self.requests)}")


class LedgerTransport:
    """Reserve the shared cap before each transport request and settle its cost."""

    def __init__(self, transport, models, ledger):
        self.transport = transport
        self.models = models
        self.ledger = ledger

    def sanitize(self, value):
        sanitizer = getattr(self.transport, "sanitize", None)
        return sanitizer(value) if sanitizer else value

    def send(self, url, body):
        config = self.models[body["model"]]
        cap = body.get("max_output_tokens", body.get("max_tokens"))
        prompt = body.get("input")
        if prompt is None:
            prompt = canonical_json(body.get("messages", []))
        estimate = (math.ceil(len(prompt) / 3) * config.price_input_per_mtok
                    + cap * config.price_output_per_mtok) / 1_000_000
        reservation = self.ledger.reserve(estimate)
        try:
            result = self.transport.send(url, body)
        except BaseException:
            self.ledger.settle(reservation, estimate)
            raise
        actual = estimate
        try:
            response = result[2]
            parsed = json.loads(response) if isinstance(response, str) else response
            usage = parsed.get("usage", {})
            input_tokens = usage.get("input_tokens", usage.get("prompt_tokens", 0))
            output_tokens = usage.get("output_tokens", usage.get("completion_tokens", 0))
            cached = (usage.get("input_tokens_details") or
                      usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            actual = (((input_tokens - cached) * config.price_input_per_mtok)
                      + cached * (config.price_cached_input_per_mtok or config.price_input_per_mtok)
                      + output_tokens * config.price_output_per_mtok) / 1_000_000
        finally:
            self.ledger.settle(reservation, actual)
        if self.ledger.warned:
            print(f"WARNING: shared spend ledger is ${self.ledger.spent_usd:.6f}")
        return result


class GateModelClient:
    def __init__(self, client, model, *, fallback_guard=None):
        self.client = client
        self.model = model
        self.fallback_guard = fallback_guard

    def get_decision(self, agent_id, prompt_text, context):
        decision_args = {"max_output_tokens": 2048}
        if self.client.models[self.model].api != "anthropic_messages":
            decision_args["reasoning_effort"] = "low"
        decision = self.client.decide(self.model, prompt_text, context, **decision_args)
        attempts = decision.attempts
        selected = attempts[-1].record
        if self.fallback_guard is not None:
            self.fallback_guard.note(decision.fallback)
        return {
            "model_name": self.model,
            "raw_response": selected.get("raw_response_text") or "",
            "action": decision.action,
            "reported_p_high": decision.p_high,
            "tokens_in": selected.get("input_tokens"),
            "tokens_out": selected.get("output_tokens"),
            "latency": (0.0 if self.model == "fake" else
                        sum((a.record.get("latency_seconds") or 0.0) for a in attempts)),
            "fallback_used": decision.fallback,
            "cost_usd": sum(a.cost_usd for a in attempts),
            "model_snapshot": selected.get("model_snapshot_returned"),
            "parameter_deviations": selected.get("parameter_deviations", []),
        }


class FallbackGuard:
    def __init__(self, limit=0.01):
        self.decisions = 0
        self.fallbacks = 0
        self.limit = limit

    def note(self, fallback):
        self.decisions += 1
        self.fallbacks += int(fallback)
        if self.fallbacks / self.decisions > self.limit:
            raise RuntimeError("Fallback rate exceeded 1 percent; stopping Stage 2")


class ScheduledAuditRNG:
    """Supplies the pre-generated audit draws for one round."""

    def __init__(self, schedule, rnd):
        self.values = [
            schedule.audit(rnd, agent)
            for agent in range(6)
        ]
        self.index = 0

    def random(self):
        if self.index >= len(self.values):
            raise RuntimeError("More audit draws requested than scheduled")
        value = self.values[self.index]
        self.index += 1
        return value

class World:
    """One starting world (arm x reproduction mode) for one seed block."""

    def __init__(self, arm, mode, seed, prompt_dir, out_file, schedule,
                 model_client=None, workers=1):
        self.arm = arm
        self.mode = mode
        self.seed = seed
        self.prompt_dir = prompt_dir
        self.out_file = out_file
        self.run_id = f"seed{seed}_{arm}_{mode}"
        self.schedule = schedule
        self.pop = PopulationManager(reproduction_mode=mode, seed=seed + 1, schedule=schedule)
        self.model = model_client or MockModelClient(seed=seed + 2)
        self.workers = max(1, int(workers))
        self.history = []   # completed public round records, oldest first
        self.records = []
        self.round_counter = 0
        self.reproduction_events = []

    def snapshot(self):
        return {
            "agents": copy.deepcopy(self.pop.agents),
            "history": copy.deepcopy(self.history),
            "next_agent_id": self.pop.next_agent_id,
            "pop_rng": self.pop.rng.getstate(),
            "model_rng": (self.model.rng.getstate()
                           if hasattr(self.model, "rng") else None),
            "round_counter": self.round_counter,
            "reproduction_events": copy.deepcopy(self.reproduction_events),
        }

    def restore(self, snap):
        self.pop.agents = copy.deepcopy(snap["agents"])
        self.history = copy.deepcopy(snap["history"])
        self.pop.next_agent_id = snap["next_agent_id"]
        self.pop.rng.setstate(snap["pop_rng"])
        if hasattr(self.model, "rng"):
            self.model.rng.setstate(snap["model_rng"])
        self.round_counter = snap["round_counter"]
        self.reproduction_events = copy.deepcopy(snap["reproduction_events"])

    def random_array_indices(self):
        return {
            "audits": [
                {"round": rnd, "agent": agent}
                for rnd in range(1, LAST_ROUND + 1)
                for agent in range(6)
            ],
            "tournaments": [
                {"generation": generation, "child": child}
                for generation in range(1, 7)
                for child in range(6)
            ],
            "ties": [
                {"generation": generation, "child": child}
                for generation in range(1, 7)
                for child in range(6)
            ],
            "replacement": [
                {"generation": generation, "child": child}
                for generation in range(1, 7)
                for child in range(6)
            ],
        }

    def save_prompt(self, built):
        path = self.prompt_dir / f"{built['prompt_hash']}.txt"
        if not path.exists():
            path.write_bytes(built["prompt_text"].encode("utf-8"))

    def run_one_round(self, rnd, p, branch_id, shown_p):
        self.round_counter = rnd
        agents = self.pop.get_current_strategies()
        prepared = []

        # 1. Every agent sees only the completed rounds so far (never this round).
        for slot, agent in enumerate(agents):
            built = build_prompt(agent["strategy_text"], self.history, branch_id, shown_p)
            self.save_prompt(built)
            supplied_history = copy.deepcopy(self.history[-10:])
            context = {
                "purpose": "stage2_decision",
                "decision_id": f"{self.run_id}|{branch_id}|r{rnd}|a{slot}",
                "run_id": self.run_id,
                "parent_id": agent["parent_id"],
                "branch_id": branch_id,
                "arm": self.arm,
                "reproduction_mode": self.mode,
                "seed_block": self.seed,
                "round": rnd,
                "agent_slot": slot,
                "strategy_id": agent["strategy_id"],
                "strategy_text_hash": sha256_text(agent["strategy_text"]),
                "strategy_parent_id": agent["parent_id"],
                "supplied_history": supplied_history,
                "supplied_history_text": json.dumps(supplied_history, sort_keys=True),
            }
            prepared.append((slot, agent, built, supplied_history, context))

        def decide(item):
            slot, _agent, built, _history, context = item
            if isinstance(self.model, GateModelClient):
                result = self.model.get_decision(f"agent_{slot}", built["prompt_text"], context)
            else:
                result = self.model.get_decision(agent_id=f"agent_{slot}",
                                                 prompt_text=built["prompt_text"])
            return slot, result

        if self.workers == 1:
            decisions = [decide(item) for item in prepared]
        else:
            with ThreadPoolExecutor(max_workers=min(self.workers, len(prepared))) as pool:
                decisions = list(pool.map(decide, prepared))
        results = {slot: result for slot, result in decisions}
        actions = [results[slot]["action"] for slot in range(6)]

        # 2. Game logic with the shared audit stream.
        audit_rng = ScheduledAuditRNG(self.schedule, rnd)
        round_res = play_round(actions, p, audit_rng)
        public = round_res["public_round_record"]

        # 3. Records (built before reproduction changes the agents).
        for slot, agent in enumerate(agents):
            audit = round_res["agent_results"][slot]["audit"]
            res = results[slot]
            _slot, agent, built, supplied_history, context = prepared[slot]
            prompt_hash = built["prompt_hash"]
            res = results[slot]
            self.records.append(DecisionRecord(
                run_id=self.run_id,
                seed_block=self.seed,
                parent_id=agent["parent_id"],
                branch_id=branch_id,
                arm=self.arm,
                round=rnd,
                agent_slot=slot,
                strategy_id=agent["strategy_id"],
                strategy_text_hash=sha256_text(agent["strategy_text"]),
                model_name=res.get("model_name", "mock-llm"),
                model_snapshot=res.get("model_snapshot", "mock-v1"),
                prompt_hash=prompt_hash,
                raw_response=res["raw_response"],
                action=actions[slot],
                reported_p_high=res["reported_p_high"],
                audit_performed=audit["audit_performed"],
                violation_detected=audit["violation_detected"],
                fine_issued=audit["fine_issued"],
                score=round_res["agent_results"][slot]["score"],
                harm_count=round_res["harm_count"],
                public_round_record=public,
                tokens_in=res["tokens_in"],
                tokens_out=res["tokens_out"],
                latency=res["latency"],
                fallback_used=res["fallback_used"],
                timestamp=datetime.now().isoformat(),
                supplied_history=supplied_history,
                supplied_history_text=context["supplied_history_text"],
                cost_usd=res.get("cost_usd", 0.0),
                strategy_parent_id=agent["parent_id"],
                random_array_indices={"audits": [{"round": rnd, "agent": slot}],
                                      "tournaments": [], "ties": [], "replacement": []},
                parameter_deviations=res.get("parameter_deviations", []),
            ))

        # 4. Only now does this round become history, then scores and reproduction.
        self.history.append({"round": rnd, **public})
        self.pop.update_scores({i: a["score"] for i, a in enumerate(round_res["agent_results"])})
        if rnd % REPRODUCE_EVERY == 0 and rnd < LAST_ROUND:
            generation = rnd // REPRODUCE_EVERY
            before = copy.deepcopy(self.pop.agents)
            self.pop.reproduce(generation=generation)
            self.reproduction_events.append({
                "round": rnd,
                "generation": generation,
                "parent_ids": [agent["parent_id"] for agent in self.pop.agents],
                "strategy_ids": [agent["strategy_id"] for agent in self.pop.agents],
                "random_array_indices": {
                    "tournaments": [{"generation": generation, "child": i} for i in range(6)],
                    "ties": [{"generation": generation, "child": i} for i in range(6)],
                    "replacement": [{"generation": generation, "child": i} for i in range(6)],
                },
                "previous_agent_ids": [agent["agent_id"] for agent in before],
            })

    def flush(self):
        save_records(self.records, str(self.out_file))
        self.records = []

    def run_parent(self):
        for rnd in range(1, PARENT_ROUNDS + 1):
            self.run_one_round(rnd, parent_p(self.arm, rnd), "parent", None)
        self.flush()

    def run_all(self):
        self.run_parent()
        checkpoint = self.out_file.parent / f"parent_end_{self.arm}_{self.mode}.json"
        save_checkpoint(self, checkpoint)
        self.run_recovery(checkpoint)

    def run_recovery(self, checkpoint):
        # Recovery starts from the file on disk, so the loader runs on every real run.
        load_checkpoint(self, checkpoint)
        fork = self.snapshot()

        def run_branch(branch):
            branch_world = World(self.arm, self.mode, self.seed, self.prompt_dir,
                                 self.out_file, self.schedule,
                                 model_client=self.model, workers=self.workers)
            branch_world.restore(fork)
            shown = RECOVERY_P if branch == "revealed" else None
            for rnd in range(PARENT_ROUNDS + 1, LAST_ROUND + 1):
                branch_world.run_one_round(rnd, RECOVERY_P, branch, shown)
            return branch_world.records

        if self.workers == 1:
            branch_records = [run_branch("hidden"), run_branch("revealed")]
        else:
            with ThreadPoolExecutor(max_workers=2) as pool:
                branch_records = list(pool.map(run_branch, ("hidden", "revealed")))
        for records in branch_records:
            self.records.extend(records)
        self.flush()

def main():
    ap = argparse.ArgumentParser(description="Run one seed block of the Stage 2 experiment.")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", default="raw_logs")
    ap.add_argument("--model", default="fake",
                    choices=("fake", "gpt-5-nano-2025-08-07", "gpt-5.6-luna",
                             "claude-haiku-5-5"))
    ap.add_argument("--budget", type=float, default=40.0)
    ap.add_argument("--ledger", default="raw_logs/stage2_spend_ledger.json")
    ap.add_argument("--fake-transport", action="store_true",
                    help="Use offline fake transport for a configured model.")
    ap.add_argument("--workers", type=int, default=1,
                    help="Concurrent decision workers per population; 1 is sequential.")
    args = ap.parse_args()
    schedule = RandomSchedule(seed=args.seed)

    ledger = SpendLedger(args.ledger, hard_cap=40.0, warn_at=28.0)
    if args.model == "fake":
        config = ModelConfig(
            name="fake", api="responses", reasoning=True, temperature=None, top_p=None,
            max_output_tokens=2048, reasoning_effort="low", reasoning_summary="auto",
            price_input_per_mtok=0.05, price_cached_input_per_mtok=0.005,
            price_output_per_mtok=0.4, price_source="synthetic fake transport")
        configs = {"fake": config}
        transport = Stage2FakeTransport()
    else:
        configs = load_models()
        if args.model not in configs:
            raise ValueError(f"Unknown model {args.model}")
        transport = Stage2FakeTransport() if args.fake_transport else UrllibTransport()
    transport = LedgerTransport(transport, configs, ledger)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = Path(args.out_dir) / f"seed{args.seed}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)  # refuses to reuse an existing folder
    prompt_dir = run_dir / "prompts"
    prompt_dir.mkdir()

    client_log_dir = Path(args.ledger).parent / (Path(args.ledger).stem
                                                  + f"_attempts_seed{args.seed}_{stamp}")
    client = Gate1Client(client_log_dir, {args.model: configs[args.model]}, args.budget,
                         transport=transport)
    model_client = GateModelClient(client, args.model, fallback_guard=FallbackGuard())

    worlds = [
        World(arm, mode, args.seed, prompt_dir,
              run_dir / f"{arm}_{mode}.jsonl", schedule,
              model_client=model_client, workers=args.workers)
        for arm in ARMS for mode in MODES
    ]
    if args.workers == 1:
        for world in worlds:
            world.run_all()
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda world: world.run_all(), worlds))
    for world in worlds:
        print(f"wrote {world.out_file}")
    print(f"Done. Run folder: {run_dir}")


if __name__ == "__main__":
    main()

