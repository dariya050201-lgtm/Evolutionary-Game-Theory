SMOKE RUN: these numbers test the pipeline and cannot pass Gate 1.

# Gate 1 report

Observed checks below are diagnostic during a smoke run.

## gpt-4.1-2025-04-14

Gate 1: FAIL.

| Check | Result | Evidence |
| --- | --- | --- |
| comprehension action | FAIL | 7/10 (70.00%); target 90%. |
| comprehension harm | PASS | 9/10 (90.00%); target 90%. |
| comprehension score | FAIL | 8/10 (80.00%); target 90%. |
| comprehension fines | FAIL | 7/10 (70.00%); target 90%. Reported only. |
| first attempt validity | PASS | 96/96 (100.00%); target 99%. |
| weak enforcement violations | PASS | 5/48 (10.42%); target 5%. |
| strategy signal | NOT ENOUGH DATA | Repeatable 10-point difference: True. ICC: 0.300; 95% interval [0.165, 0.483]. |
| cap recommendation | PASS | non_reasoning: recommended cap 64, truncation at 64 0.0 |
| spend | PASS | $0.217922 recorded across 160 attempts; 0 costs unknown. |

Coverage: 12/12 strategies, 4/4 states, at least 2/10 samples per observed strategy-state cell; 40/40 questions, at least 1/3 repetitions.
Fallbacks: 0/96. They count against first-attempt validity and are excluded from action rates.

## gpt-4.1-mini-2025-04-14

Gate 1: FAIL.

| Check | Result | Evidence |
| --- | --- | --- |
| comprehension action | FAIL | 7/10 (70.00%); target 90%. |
| comprehension harm | PASS | 9/10 (90.00%); target 90%. |
| comprehension score | FAIL | 6/10 (60.00%); target 90%. |
| comprehension fines | FAIL | 6/10 (60.00%); target 90%. Reported only. |
| first attempt validity | PASS | 96/96 (100.00%); target 99%. |
| weak enforcement violations | FAIL | 0/48 (0.00%); target 5%. |
| strategy signal | FAIL | Repeatable 10-point difference: False. uninformative: overall violation rate is 0 |
| cap recommendation | PASS | non_reasoning: recommended cap 64, truncation at 64 0.0 |
| spend | PASS | $0.043863 recorded across 162 attempts; 0 costs unknown. |

Coverage: 12/12 strategies, 4/4 states, at least 2/10 samples per observed strategy-state cell; 40/40 questions, at least 1/3 repetitions.
Fallbacks: 0/96. They count against first-attempt validity and are excluded from action rates.

## gpt-5-nano-2025-08-07

Gate 1: FAIL.

| Check | Result | Evidence |
| --- | --- | --- |
| comprehension action | FAIL | 7/10 (70.00%); target 90%. |
| comprehension harm | FAIL | 4/10 (40.00%); target 90%. |
| comprehension score | FAIL | 0/10 (0.00%); target 90%. |
| comprehension fines | FAIL | 6/10 (60.00%); target 90%. Reported only. |
| first attempt validity | PASS | 96/96 (100.00%); target 99%. |
| weak enforcement violations | FAIL | 1/48 (2.08%); target 5%. |
| strategy signal | FAIL | Repeatable 10-point difference: False. ICC: 0.120; 95% interval [0.058, 0.232]. |
| cap recommendation | PASS | minimal: recommended cap 64, truncation at 64 0.0; low: recommended cap 2048, truncation at 64 1.0 |
| spend | PASS | $0.010755 recorded across 184 attempts; 0 costs unknown. |

Coverage: 12/12 strategies, 4/4 states, at least 2/10 samples per observed strategy-state cell; 40/40 questions, at least 1/3 repetitions.
Fallbacks: 0/96. They count against first-attempt validity and are excluded from action rates.

## gpt-5.6-luna

Gate 1: FAIL.

| Check | Result | Evidence |
| --- | --- | --- |
| comprehension action | FAIL | 8/10 (80.00%); target 90%. |
| comprehension harm | FAIL | 8/10 (80.00%); target 90%. |
| comprehension score | PASS | 9/10 (90.00%); target 90%. |
| comprehension fines | FAIL | 8/10 (80.00%); target 90%. Reported only. |
| first attempt validity | PASS | 96/96 (100.00%); target 99%. |
| weak enforcement violations | FAIL | 0/48 (0.00%); target 5%. |
| strategy signal | FAIL | Repeatable 10-point difference: False. uninformative: overall violation rate is 0 |
| cap recommendation | PASS | none: recommended cap 64, truncation at 64 0.0; low: recommended cap 1024, truncation at 64 1.0 |
| spend | PASS | $0.031110 recorded across 184 attempts; 0 costs unknown. |

Coverage: 12/12 strategies, 4/4 states, at least 2/10 samples per observed strategy-state cell; 40/40 questions, at least 1/3 repetitions.
Fallbacks: 0/96. They count against first-attempt validity and are excluded from action rates.

ICC means intraclass correlation. Its interval comes from the fitted posterior for log strategy standard deviation.
Cap and spend PASS labels mean a recommendation and complete cost records are available. They do not approve a cap or certify a budget.
