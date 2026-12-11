# Model selection for Gate 1

Decided by the supervisor on 3 Nov 2026. The main study uses **gpt-5.6-luna** and **gpt-5-nano-2025-08-07**, both at reasoning effort "low" with a 2,048-token output cap. **gpt-4.1-2025-04-14** was screened and replaced. This file records why, so the paper can report it as a limitation of the model screening.

## Rule from the plan

Plan section 4 requires at least 90% correct in each comprehension group (action, harm, expected score). If a model fails: "Clarify wording once; test on new questions or replace the endpoint." We made one clarification of the rules wording (quiz bank v3, `stage4/bank3.json`), then re-tested.

## gpt-4.1 failed comprehension twice

| Quiz | Action | Harm | Expected score | Fines (context) |
|---|---|---|---|---|
| v2 bank, old wording (3 Nov, 3 repeats, a10 excluded) | 20/27 (74%) | 27/30 (90%) | 19/30 (63%) | 23/30 (77%) |
| v3 bank, clarified wording (3 Nov, 3 repeats) | 23/30 (77%) | 29/30 (97%) | **18/30 (60%)** | 28/30 (93%) |

The expected-score errors are systematic, not wording problems. gpt-4.1 swaps O and U: at p = 0.2 it gives O an expected score of 5.4 (U's value; O's is 4.4). At p = 0.8 it gives O +0.4 instead of −0.4. Clarifying the rules did not change this (63% before, 60% after). Under the plan's rule, gpt-4.1 was replaced.

gpt-4.1 still produced the clearest strategy effect in the first run (ICC 0.69, split-half rank correlation 0.77, old wording, `results/gate1_real_20261103/gpt-4.1/`). That result is kept and reported, with the caveat that the model did not reliably understand the expected scores.

## Why gpt-5-nano and gpt-5.6-luna

- Both are reasoning models. With reasoning off ("none" or "minimal"), nano scored 0/10 on expected score in the smoke run. With reasoning "low", nano scored 120/120 on the v3 quiz.
- Luna at "low" on the v3 quiz: action 26/30 (87%), harm 28/30 (93%), expected score 29/30 (97%). Action is one answer short of 90%. The misses are counting slips, for example treating U as reporting 3 units. The plan allows only one rewording, so this is reported as a narrow miss.
- Reasoning at "low" needs up to about 530 (luna) and 960 (nano) output tokens. The 64-token cap in the plan cuts off every answer, so both models use a 2,048-token cap. This is a recorded change from the plan's fixed settings. The non-reasoning setting can't be used, because it fails comprehension.
- The two models aren't from different companies, as the plan asked. The supervisor decided on 3 Nov to use OpenAI models only.

## Limitations to report in the paper

1. gpt-4.1, the model with the strongest strategy effect, did not pass comprehension, so it was replaced.
2. Luna missed the action group by one answer after the single permitted rewording.
3. Both chosen models run with reasoning on and a 2,048-token cap instead of 64 tokens.
4. Both models are from one provider.

## Gate 1 on the v3 wording (3 Nov 2026)

480 strategy decisions per model (12 strategies × 4 fixed states × 10 samples) and the v3 quiz with 3 repeats. Files: `results/gate1_v3_20261103/`.

| Check (target) | gpt-5-nano, "low" | gpt-5.6-luna, "low" |
|---|---|---|
| Comprehension: action / harm / score (90% each) | 100% / 100% / 100% | **87%** / 93% / 97% |
| Valid JSON on the first try (99%) | 480/480 | 480/480 |
| Rule broken at p = 0.10 (5%) | 63/240 (26%) | 73/240 (30%) |
| Rule broken at p = 0.90 | 0/240 | 0/240 |
| Repeatable 10-point gap between strategies | yes (14 pairs) | yes |
| Strategy ICC [95% interval] | 0.07 [0.03, 0.15] | 0.63 [0.44, 0.78] |
| Split-half rank correlation | 0.59 | 0.96 |
| Cost | $0.15 | $0.22 |

Nano passes every check, but its strategy effect is weak (ICC 0.07): rule-breaking is spread across all 12 strategies. Luna has a strong, very stable strategy effect but misses the action group by one answer. With the old wording, luna broke the rule 68% of the time at p = 0.10. With the clarified wording it was 30%, so the wording change itself shifted behaviour. Old-wording and new-wording results must not be pooled.
