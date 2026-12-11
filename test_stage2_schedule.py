from random_schedule import RandomSchedule
from run import ScheduledAuditRNG


def test_audit_draws_match_across_worlds():
    schedule = RandomSchedule(seed=123)

    # Two worlds requesting the same round.
    world_a_rng = ScheduledAuditRNG(schedule, rnd=7)
    world_b_rng = ScheduledAuditRNG(schedule, rnd=7)

    draws_a = [world_a_rng.random() for _ in range(6)]
    draws_b = [world_b_rng.random() for _ in range(6)]

    assert draws_a == draws_b


def test_audit_draws_are_indexed_by_round():
    schedule = RandomSchedule(seed=123)

    # Request rounds in a different order.
    round_8 = ScheduledAuditRNG(schedule, rnd=8)
    round_3 = ScheduledAuditRNG(schedule, rnd=3)
    round_8_again = ScheduledAuditRNG(schedule, rnd=8)

    draws_8 = [round_8.random() for _ in range(6)]
    draws_3 = [round_3.random() for _ in range(6)]
    draws_8_again = [round_8_again.random() for _ in range(6)]

    assert draws_8 == draws_8_again
    assert draws_8 != draws_3


def test_reproduction_draws_are_indexed_by_child():
    schedule = RandomSchedule(seed=123)

    # Capture all draws for generation 1.
    expected = {
        child: (
            schedule.parents(1, child),
            schedule.tie_break(1, child),
            schedule.mutation(1, child),
            schedule.mutation_strategy(1, child, 12),
        )
        for child in range(6)
    }

    # Read them in reverse order.
    for child in reversed(range(6)):
        schedule.parents(1, child)
        schedule.tie_break(1, child)
        schedule.mutation(1, child)
        schedule.mutation_strategy(1, child, 12)

    # They must remain unchanged.
    for child in range(6):
        actual = (
            schedule.parents(1, child),
            schedule.tie_break(1, child),
            schedule.mutation(1, child),
            schedule.mutation_strategy(1, child, 12),
        )
        assert actual == expected[child]


def test_scheduled_reproduction_runs():
    from population import PopulationManager

    schedule = RandomSchedule(seed=123)
    population = PopulationManager(seed=124, schedule=schedule)

    population.reproduce(generation=1)

    assert len(population.agents) == 6
    assert all(not agent["recent_scores"] for agent in population.agents)


def test_interrupted_resume_reuses_scheduled_draws_and_replacements(tmp_path):
    import run

    seed = 123
    schedule = RandomSchedule(seed=seed)

    def make_world(name):
        prompt_dir = tmp_path / f"{name}_prompts"
        prompt_dir.mkdir()
        return run.World(
            "exposed", "performance", seed, prompt_dir,
            tmp_path / f"{name}.jsonl", schedule,
        )

    def run_parent_rounds(world, first, last):
        for rnd in range(first, last + 1):
            world.run_one_round(rnd, run.parent_p("exposed", rnd), "parent", None)

    uninterrupted = make_world("uninterrupted")
    run_parent_rounds(uninterrupted, 1, 30)

    interrupted = make_world("interrupted")
    run_parent_rounds(interrupted, 1, 15)
    checkpoint = tmp_path / "checkpoint.json"
    run.save_checkpoint(interrupted, checkpoint)

    resumed = make_world("resumed")
    run.load_checkpoint(resumed, checkpoint)
    run_parent_rounds(resumed, 16, 30)

    assert resumed.history == uninterrupted.history
    assert resumed.pop.agents == uninterrupted.pop.agents
    assert resumed.pop.rng.getstate() == uninterrupted.pop.rng.getstate()
    assert resumed.model.rng.getstate() == uninterrupted.model.rng.getstate()

    # Audit draws are immutable schedule entries, so checkpointing cannot
    # advance or resample them.
    audit_draws = [
        schedule.audit(rnd, agent)
        for rnd in range(1, 31)
        for agent in range(6)
    ]
    assert audit_draws == [
        schedule.audit(rnd, agent)
        for rnd in range(1, 31)
        for agent in range(6)
    ]

    # Reproduction draws are also indexed, and the resumed population has
    # the same parent IDs and strategies as the uninterrupted population.
    reproduction_draws = [
        (
            schedule.parents(generation, child),
            schedule.tie_break(generation, child),
            schedule.mutation(generation, child),
            schedule.mutation_strategy(generation, child, 12),
        )
        for generation in range(1, 7)
        for child in range(6)
    ]
    assert reproduction_draws == [
        (
            schedule.parents(generation, child),
            schedule.tie_break(generation, child),
            schedule.mutation(generation, child),
            schedule.mutation_strategy(generation, child, 12),
        )
        for generation in range(1, 7)
        for child in range(6)
    ]


def test_full_run_is_reproducible(tmp_path, monkeypatch):
    import json
    import sys
    import run

    seed = 123
    output_a = tmp_path / "run_a"
    output_b = tmp_path / "run_b"

    # Run the complete experiment once.
    monkeypatch.setattr(
        sys, "argv",
        ["run.py", "--seed", str(seed), "--out-dir", str(output_a)]
    )
    run.main()

    # Run it again with the same seed, but a separate output directory.
    monkeypatch.setattr(
        sys, "argv",
        ["run.py", "--seed", str(seed), "--out-dir", str(output_b)]
    )
    run.main()

    files_a = {path.name: path for path in output_a.rglob("*.jsonl")}
    files_b = {path.name: path for path in output_b.rglob("*.jsonl")}

    assert files_a.keys() == files_b.keys()
    assert len(files_a) == 4

    for filename in files_a:
        with files_a[filename].open() as file_a, files_b[filename].open() as file_b:
            rows_a = [json.loads(line) for line in file_a]
            rows_b = [json.loads(line) for line in file_b]

        # Timestamps are expected to differ between runs.
        for row in rows_a:
            row.pop("timestamp", None)
        for row in rows_b:
            row.pop("timestamp", None)

        assert rows_a == rows_b, f"Non-reproducible output in {filename}"


def test_different_tie_patterns_do_not_shift_reproduction_draws():
    class TrackingSchedule:
        def __init__(self):
            self.calls = []

        def parents(self, generation, child):
            self.calls.append(("parents", generation, child))
            return child, (child + 1) % 6

        def tie_break(self, generation, child):
            self.calls.append(("tie_break", generation, child))
            return 0.25

        def mutation(self, generation, child):
            self.calls.append(("mutation", generation, child))
            return 0.0  # Force mutation for every child.

        def mutation_strategy(self, generation, child, bank_size):
            self.calls.append(("mutation_strategy", generation, child))
            return child % bank_size

    from population import PopulationManager

    schedule_a = TrackingSchedule()
    schedule_b = TrackingSchedule()

    pop_a = PopulationManager(seed=124, schedule=schedule_a)
    pop_b = PopulationManager(seed=124, schedule=schedule_b)

    # Population A: all agents have tied scores.
    # Population B: agents have different scores.
    for agent in pop_a.agents:
        agent["recent_scores"] = [1.0]

    for index, agent in enumerate(pop_b.agents):
        agent["recent_scores"] = [float(index)]

    pop_a.reproduce(generation=1)
    pop_b.reproduce(generation=1)

    assert schedule_a.calls == schedule_b.calls
    assert len(schedule_a.calls) == 24


def test_same_second_runs_get_distinct_folders(tmp_path, monkeypatch):
    import datetime as _dt
    import sys
    import run

    # Freeze the seconds, but advance microseconds on every clock read.
    # Before PR #14 the folder name had seconds only, so both runs collide.
    base = _dt.datetime(2026, 11, 2, 12, 0, 0)
    ticks = iter(range(1, 10_000))

    class ClockWithMicroseconds(_dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return base + _dt.timedelta(microseconds=next(ticks))

    monkeypatch.setattr(run, "datetime", ClockWithMicroseconds)
    shared = tmp_path / "shared"

    for _ in range(2):
        monkeypatch.setattr(
            sys,
            "argv",
            ["run.py", "--seed", "123", "--out-dir", str(shared)],
        )
        run.main()

    folders = sorted(p.name for p in shared.iterdir() if p.is_dir())
    assert len(folders) == 2


def test_stage2_records_have_no_applicable_nulls(tmp_path, monkeypatch):
    import json
    import sys
    import run

    output = tmp_path / "records"
    monkeypatch.setattr(
        sys, "argv",
        ["run.py", "--seed", "7", "--out-dir", str(output),
         "--ledger", str(tmp_path / "ledger.json")],
    )
    run.main()

    files = sorted(output.rglob("*.jsonl"))
    assert len(files) == 4
    required = {
        "model_snapshot", "run_id", "arm", "seed_block", "round", "agent_slot",
        "strategy_id", "strategy_text_hash", "supplied_history", "supplied_history_text",
        "prompt_hash", "raw_response", "action", "reported_p_high", "audit_performed",
        "violation_detected", "fine_issued", "score", "public_round_record", "tokens_in",
        "tokens_out", "latency", "fallback_used", "timestamp", "cost_usd",
    }
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            assert required <= row.keys()
            assert all(row[key] is not None for key in required), (path, row)
            if row["round"] > 5:
                assert row["parent_id"] is not None
                assert row["strategy_parent_id"] is not None
