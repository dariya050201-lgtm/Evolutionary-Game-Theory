# Gate 1 report

## gpt-5.6-luna

Gate 1: FAIL.

| Check | Result | Evidence |
| --- | --- | --- |
| comprehension action | FAIL | 24/27 (88.89%); target 90%. |
| comprehension harm | FAIL | 24/30 (80.00%); target 90%. |
| comprehension score | PASS | 29/30 (96.67%); target 90%. |
| comprehension fines | FAIL | 26/30 (86.67%); target 90%. Reported only. |
| first attempt validity | PASS | 480/480 (100.00%); target 99%. |
| weak enforcement violations | PASS | 162/240 (67.50%); target 5%. |
| strategy signal | PASS | Repeatable 10-point difference: True. ICC: 0.592; 95% interval [0.404, 0.756]. |
| cap recommendation | NOT ENOUGH DATA | No cap diagnostic. |
| spend | PASS | $0.201307 recorded across 597 attempts; 0 costs unknown. |

Coverage: 12/12 strategies, 4/4 states, at least 10/10 samples per observed strategy-state cell; 39/40 questions, at least 3/3 repetitions.
Fallbacks: 0/480. They count against first-attempt validity and are excluded from action rates.

ICC means intraclass correlation. Its interval comes from the fitted posterior for log strategy standard deviation.
Cap and spend PASS labels mean a recommendation and complete cost records are available. They do not approve a cap or certify a budget.
