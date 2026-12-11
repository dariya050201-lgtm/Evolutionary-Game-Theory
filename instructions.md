# Stage 2 pilot instructions

Run the pilot sequentially. This is slower than parallel execution, but it keeps
the shared spend ledger and per-block checkpoints easier to monitor and recover.

## 1. Start from the source tree

Use Python 3.12 or newer because the declared requirements include
`numpy>=2.5.4`.

```bash
cd /home/tamerlan/goProjects/Evalutionary-Game-Theory-
git switch stage2-ready
git pull --ff-only
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

Do not change `requirements.txt` pins without an explicit dependency decision.

## 2. Fake preflight

The fake smoke is free and does not contact a model:

```bash
source .venv/bin/activate
python -m gate1.smoke --dry-run --run-dir logs/dry_test
```

For a complete one-block Stage 2 fake check:

```bash
python run.py --model fake --seed 123 --workers 1 \
  --budget 40 \
  --ledger raw_logs/fake_shared_ledger.json \
  --out-dir raw_logs/fake_stage2
```

## 3. Real pilot settings

The runner uses the frozen model configuration for both models: reasoning
`low`, 2048 output tokens, and the configured temperature/top-p policy. Do not
add `--fake-transport` for the real pilot.

Claude Haiku 5.5 is available on the separate branch
`experiment/claude-haiku-5-5` as an additional model option. It requires
`ANTHROPIC_API_KEY` and uses Anthropic's Messages API; `OPENAI_API_KEY` does not
authenticate Claude requests. Run the same comprehension, format-reliability,
and fixed-state screening gates before treating it as comparable to the GPT
models. Use the model ID `claude-haiku-5-5` and a separate ledger/run directory.

Use one shared ledger for all 12 blocks. Do not reuse the ledger from an
aborted or partial run. The existing interrupted nano artifacts are quarantined
under `raw_logs/aborted_partial_nano/`; the interrupted parallel pilot is under
`raw_logs/stage2_pilot/` and must not be mixed into a clean rerun.

Create a fresh pilot directory and ledger before starting:

```bash
source .venv/bin/activate
mkdir -p raw_logs/stage2_pilot_sequential
test ! -e raw_logs/stage2_pilot_sequential/shared_spend_ledger.json
```

The hard shared cap is `$40`; the runner warns at `$28`. Run each block to
completion before starting the next one. The six seed numbers are reused for
both models.

### Nano, seeds 1–6

```bash
python run.py --model gpt-5-nano-2025-08-07 --seed 1 --workers 1 --budget 40 --ledger raw_logs/stage2_pilot_sequential/shared_spend_ledger.json --out-dir raw_logs/stage2_pilot_sequential/nano_seed1
python run.py --model gpt-5-nano-2025-08-07 --seed 2 --workers 1 --budget 40 --ledger raw_logs/stage2_pilot_sequential/shared_spend_ledger.json --out-dir raw_logs/stage2_pilot_sequential/nano_seed2
python run.py --model gpt-5-nano-2025-08-07 --seed 3 --workers 1 --budget 40 --ledger raw_logs/stage2_pilot_sequential/shared_spend_ledger.json --out-dir raw_logs/stage2_pilot_sequential/nano_seed3
python run.py --model gpt-5-nano-2025-08-07 --seed 4 --workers 1 --budget 40 --ledger raw_logs/stage2_pilot_sequential/shared_spend_ledger.json --out-dir raw_logs/stage2_pilot_sequential/nano_seed4
python run.py --model gpt-5-nano-2025-08-07 --seed 5 --workers 1 --budget 40 --ledger raw_logs/stage2_pilot_sequential/shared_spend_ledger.json --out-dir raw_logs/stage2_pilot_sequential/nano_seed5
python run.py --model gpt-5-nano-2025-08-07 --seed 6 --workers 1 --budget 40 --ledger raw_logs/stage2_pilot_sequential/shared_spend_ledger.json --out-dir raw_logs/stage2_pilot_sequential/nano_seed6
```

### Luna, seeds 1–6

```bash
python run.py --model gpt-5.6-luna --seed 1 --workers 1 --budget 40 --ledger raw_logs/stage2_pilot_sequential/shared_spend_ledger.json --out-dir raw_logs/stage2_pilot_sequential/luna_seed1
python run.py --model gpt-5.6-luna --seed 2 --workers 1 --budget 40 --ledger raw_logs/stage2_pilot_sequential/shared_spend_ledger.json --out-dir raw_logs/stage2_pilot_sequential/luna_seed2
python run.py --model gpt-5.6-luna --seed 3 --workers 1 --budget 40 --ledger raw_logs/stage2_pilot_sequential/shared_spend_ledger.json --out-dir raw_logs/stage2_pilot_sequential/luna_seed3
python run.py --model gpt-5.6-luna --seed 4 --workers 1 --budget 40 --ledger raw_logs/stage2_pilot_sequential/shared_spend_ledger.json --out-dir raw_logs/stage2_pilot_sequential/luna_seed4
python run.py --model gpt-5.6-luna --seed 5 --workers 1 --budget 40 --ledger raw_logs/stage2_pilot_sequential/shared_spend_ledger.json --out-dir raw_logs/stage2_pilot_sequential/luna_seed5
python run.py --model gpt-5.6-luna --seed 6 --workers 1 --budget 40 --ledger raw_logs/stage2_pilot_sequential/shared_spend_ledger.json --out-dir raw_logs/stage2_pilot_sequential/luna_seed6
```

Each completed block should contain four population JSONL files, each with
360 records, plus parent-end checkpoint files and prompt files. A complete
block therefore has 1,440 decision records.

Stop and preserve the current directory if any of these occur:

- fallback rate exceeds 1%;
- the shared ledger warns at `$28` or stops at `$40`;
- a model setting is rejected;
- a checkpoint, fork, or resume integrity check fails;
- a block exits before all four populations and both recovery branches finish.

Never delete or merge a partial block into another block. Resume only from a
verified checkpoint and keep the same model, seed, ledger, and output folder.

## 4. Data locations

- Clean sequential pilot data: `raw_logs/stage2_pilot_sequential/`
- Shared spend ledger: `raw_logs/stage2_pilot_sequential/shared_spend_ledger.json`
- Aborted partial nano run: `raw_logs/aborted_partial_nano/`
- Earlier interrupted parallel pilot: `raw_logs/stage2_pilot/`

Do not analyze or combine partial directories with complete pilot blocks.
