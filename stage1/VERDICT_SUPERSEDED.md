# Stage 1 verdict: superseded

The Stage 1 verdict "FEASIBLE" (stage1/feasibility_summary.csv,
stage1/feasibility_gate_summary.csv, stage1/gpt-4.1-mini.json,
stage1/gpt-4.1.json) no longer counts.

Reason: the comprehension gate used one question per group (5 in total),
and the model was recorded as "latest", which is not a dated snapshot.

The Stage 2 comprehension banks replaced it. The team has since retired
the banks in favour of the 40-question quiz in model_screening.py (10 per
group: action, harm, fine, score; 90% needed in EACH group). The bank
results below are kept as a record.

Each bank has 40 questions, 10 per group, asked 3 times, on the dated
snapshots gpt-4.1-mini-2025-04-14 and gpt-4.1-2025-04-14.

Overall accuracy:
- Bank 1: 75% (gpt-4.1-mini), 75% (gpt-4.1)
- Bank 2: 80% (gpt-4.1-mini), 77.5% (gpt-4.1)

Overall accuracy is below 90% for both models in both banks. By question
group, 12 of 16 model-bank-group results are below 90% (point estimates,
30 calls per group). Only gpt-4.1-mini on harm (93%, 97%) and fines
(100%, 90%) reaches 90%.

The wrong-answer breakdown for the retired banks is in
step1_output/wrong_answer_table.csv. The breakdown for the new quiz comes from
step1_sort_wrong_answers_quiz.py once model_screening.py has been run.

The route decision (main study, Fallback A or Fallback B) must not use the
Stage 1 verdict.