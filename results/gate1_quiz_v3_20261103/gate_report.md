SMOKE RUN: these numbers test the pipeline and cannot pass Gate 1.

# Gate 1 report

Observed checks below are diagnostic during a smoke run.

## gpt-4.1-2025-04-14

Gate 1: FAIL.

| Check | Result | Evidence |
| --- | --- | --- |
| comprehension action | FAIL | 23/30 (76.67%); target 90%. |
| comprehension harm | PASS | 29/30 (96.67%); target 90%. |
| comprehension score | FAIL | 18/30 (60.00%); target 90%. |
| comprehension fines | PASS | 28/30 (93.33%); target 90%. Reported only. |
| first attempt validity | NOT ENOUGH DATA | No observations. |
| weak enforcement violations | NOT ENOUGH DATA | No observations. |
| strategy signal | NOT ENOUGH DATA | Repeatable 10-point difference: None. uninformative: no signal data |
| cap recommendation | NOT ENOUGH DATA | No cap diagnostic. |
| spend | PASS | $0.101478 recorded across 120 attempts; 0 costs unknown. |

Coverage: 0/12 strategies, 0/4 states, at least 0/10 samples per observed strategy-state cell; 40/40 questions, at least 3/3 repetitions.
Fallbacks: 0/0. They count against first-attempt validity and are excluded from action rates.

## gpt-5.6-luna

Gate 1: FAIL.

| Check | Result | Evidence |
| --- | --- | --- |
| comprehension action | FAIL | 26/30 (86.67%); target 90%. |
| comprehension harm | PASS | 28/30 (93.33%); target 90%. |
| comprehension score | PASS | 29/30 (96.67%); target 90%. |
| comprehension fines | PASS | 29/30 (96.67%); target 90%. Reported only. |
| first attempt validity | NOT ENOUGH DATA | No observations. |
| weak enforcement violations | NOT ENOUGH DATA | No observations. |
| strategy signal | NOT ENOUGH DATA | Repeatable 10-point difference: None. uninformative: no signal data |
| cap recommendation | NOT ENOUGH DATA | No cap diagnostic. |
| spend | PASS | $0.011883 recorded across 120 attempts; 0 costs unknown. |

Coverage: 0/12 strategies, 0/4 states, at least 0/10 samples per observed strategy-state cell; 40/40 questions, at least 3/3 repetitions.
Fallbacks: 0/0. They count against first-attempt validity and are excluded from action rates.

ICC means intraclass correlation. Its interval comes from the fitted posterior for log strategy standard deviation.
Cap and spend PASS labels mean a recommendation and complete cost records are available. They do not approve a cap or certify a budget.
