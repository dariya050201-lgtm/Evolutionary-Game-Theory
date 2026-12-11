# Wrong-answer table: 40-question quiz (model screening, 3 Nov 2026)

Source: Tamerlan's screening results on branch `screening`, commit 2664d38
(`model_screening/gpt41_pair/` and `model_screening/luna_nano/`), run with the
40-question quiz in `model_screening.py` (10 questions each in action, harm,
fine, score). Answer keys in the result files match the quiz; none differ.

Made with:

    python3 step1_sort_wrong_answers_quiz.py --results-dir <folder with the 4 JSONs> --out-dir step1_output_quiz

Pass rule: at least 90% (9 of 10) in EACH group.

| Model | action | harm | fine | score | overall | passes |
|---|---|---|---|---|---|---|
| gpt-4.1-mini | 9/10 | 9/10 | 9/10 | **7/10** | 34/40 | no |
| gpt-4.1 | 9/10 | **8/10** | 10/10 | **7/10** | 34/40 | no |
| gpt-5-nano | 10/10 | 10/10 | 10/10 | 9/10 | 39/40 | yes |
| gpt-5.6-luna | 10/10 | 10/10 | 10/10 | 9/10 | 39/40 | yes |

14 wrong answers in total: 7 arithmetic slips, 6 wrong rule, 1 wrong format
(slip tolerance 1.0). All 4 models miss at least one expected-score question;
nano and luna pass with exactly 9/10 in the score group, so one more score
mistake would fail them.

gpt-4o-mini was not screened: the model has been shut down.

Files:
- `wrong_answer_table.csv` — counts per model and group, with error types.
- `wrong_answer_details.csv` — every wrong answer with question, key, model answer and type.
- `slip_tolerance_sensitivity.csv` — slip/rule split at tolerance 0, 1, 2 (the total wrong count does not change).
