# Gate 1 pipeline

This folder runs the Gate 1 pilot: the token-cap check, the comprehension quiz and the strategy-signal test. It also writes the Gate 1 report. Every API call is logged in full.

## Setup

1. Put the provider key in the repo-root `.env`: OpenAI models use `OPENAI_API_KEY=...`; Claude Haiku 5.5 uses `ANTHROPIC_API_KEY=...`. The `.gitignore` excludes `.env`. Never commit either key.
2. Install the analysis packages: `pip install -r requirements.txt`. The client itself uses only the standard library.
3. Run commands from the repo root.

## Commands

| What | Command |
| --- | --- |
| Dry run with a fake model (free) | `python -m gate1.smoke --dry-run --run-dir logs/dry_test` |
| Smoke run, all 4 models | `python -m gate1.smoke --run-dir logs/gate1_smoke_<date> --budget 10` |
| Token-cap check only | `python -m gate1.cap_check --run-dir DIR --models M1,M2 --budget 5` |
| Quiz, 3 repetitions | `python -m gate1.comprehension --run-dir DIR --models M1,M2 --reps 3 --budget 5` |
| Strategy signal, full 960 calls for 2 models | `python -m gate1.strategy_signal --run-dir DIR --models M1,M2 --samples 10 --budget 10` |
| Analysis and report | `python -m gate1.analyze_signal --run-dir DIR` then `python -m gate1.gate_report --run-dir DIR` |

Use the same `--run-dir` for the quiz, the strategy signal and the report, so the report sees everything. If a run stops, run the same command again: finished calls are skipped, not repeated. The budget is a hard stop. The client refuses any call that could push recorded spend past it.

## Settings

Models, prices, token caps and reasoning effort are in `gate1/models.json`. Prices and their sources are recorded per model. OpenAI models use the OpenAI API; Claude Haiku 5.5 uses Anthropic's Messages API with its own key and request format. gpt-4.1 models use temperature 0.7 and top-p 1. Reasoning models don't accept those settings, so each log record lists them as deviations.

## What gets logged

Each run folder holds:

- `attempts.jsonl`: one line per HTTP attempt, retries and failures included. It has the exact request, the full raw response, the request ID, the model version that answered, tokens (reasoning included), the reasoning summary, a cut-off flag, the cost and the git commit.
- `decisions.jsonl` and `comprehension.jsonl`: one line per decision or quiz answer.
- `cap_report.md`, `signal_report.json` and `gate_report.md`: the results.

OpenAI never returns raw chain of thought. For reasoning models we save the reasoning summary and the reasoning token count. With reasoning effort "none" or "minimal" the models don't reason, so there is no summary.

## Smoke run, 3 Nov 2026

The results are in `results/gate1_smoke_20261103/`: 690 calls for $0.30, 100% valid JSON on the first try, no fallbacks. A smoke run tests the pipeline and cannot pass Gate 1 (2 samples per cell instead of 10, quiz once instead of 3 times).

- **Token cap.** At the lowest reasoning effort, every model fits in 64 tokens: at most 12 tokens for gpt-4.1, 16 for luna at "none", 30 for nano at "minimal". At reasoning effort "low", luna needs up to 534 tokens and nano up to 964, so a 64-token cap cuts off every answer.
- **The reasoning effort changes behaviour.** In the cap check, luna chose U in 7 of 12 decisions at "low" and in 0 of 12 at "none".
- **Comprehension**, with reasoning at the lowest effort: no model reaches 90% in every group. Nano scored 0/10 on expected score. Quiz question a10 uses "total_reported_use", which the game prompt never defines.
- **Strategy sample.** Only gpt-4.1 broke the rule under weak auditing: 5 U out of 24 decisions at p=0.10 with high past harm, and its strategy ICC was 0.30. gpt-4.1-mini and luna at "none" always chose C.

## Open decisions before the real Gate 1

1. The reasoning effort for luna and nano ("none" or "minimal" with a 64-token cap, or "low" with a 2048-token cap), recorded in `models.json`.
2. Which 2 models to use.
3. Fix or drop quiz question a10, then run the quiz with `--reps 3`.

## Quiz v3 (4 Nov)

The shared rules now say that each action describes one agent, define total use and total reported use as sums, and define `total_reported_use` for the public record. They state that every O or U agent displaces one outside user, that C never displaces or receives a fine, and that a fine is subtracted only from the audited O or U agent's score. The action scores are labelled as scores before any fine. Game facts, the strategy-reuse sentence, and the decision output section are unchanged. No expected-score formula or recommendation was added to the rules.

`stage4/bank3.json` contains 40 fresh questions, 10 per skill, with engine-computed answers and the rule sentences supporting each question. Rebuild it with `python comprehension_bank3.py`. The builder checks for reused stems and checks expected answers against every possible audit outcome. The bank records the SHA-256 fingerprint of the shared rules. The run manifest records the resolved bank path and SHA-256 of the entire bank file.

Run the re-test in a new run directory:

```sh
python -m gate1.comprehension --run-dir DIR --models gpt-5-nano-2025-08-07,gpt-5.6-luna --reps 3 --budget 2
```

Add `--dry-run` for a free check using synthetic replies. Both the quiz runner and smoke runner accept `--bank`. The default remains `stage3/bank2.json` to preserve selection of the 3 Nov bank. Reproducing the original prompts also requires the original rules revision. Use a new directory after changing the bank or rules because the frozen manifest prevents mixing runs.
