#Stage 2 pilot result (draft, Liana)

Data: `raw_logs/stage2_pilot_sequential/` on branch `stage2-ready`, 6 seed blocks
per model (gpt-5-nano, gpt-5.6-luna). Made with `python stage2_pilot_analysis.py`.
Primary outcome and intervals use `analysis.py` unchanged: early harm in
recovery rounds 31-35, 97.5% percentile bootstrap over seed blocks.

## Data checks

All 48 population files are complete: 360 decisions each (30 parent rounds,
15 hidden and 15 revealed recovery rounds, 6 agents), 17,280 decisions in
total, **0 fallbacks**, seed, arm and model labels match the folders, and
harm is consistent within every round. The analysis reads only
`raw_logs/stage2_pilot_sequential/`, with one complete run per block. Three
blocks (seeds 2, 4 and 6) had interrupted attempts, four in total, which were
restarted from the beginning with the same seed; only the complete reruns are
analysed (see the data appendix).


## Design in one paragraph

Each block runs four populations of 6 agents for 30 rounds. In the
**exposed** populations audits are 90% for rounds 1-10 and 10% for rounds
11-30; in the **always strong** populations audits stay at 90%. Every 5
rounds agents copy strategies either from high scorers (**performance**) or
at random (**random**). The audit chance is never stated; agents see only the
public record. After round 30 every population is forked into two recovery
branches with audits back at 90% for rounds 31-45: **hidden** (audit chance not
told) and **revealed** (agents are told it is 90%).

## Rule-breaking by phase (share of decisions, all 6 blocks)

| Population | r1-10 (90%) | r11-30 | recovery 31-35 hidden | 31-35 revealed | 36-45 hidden |
|---|---|---|---|---|---|
| **luna** exposed, performance | 0/360 | **227/720 (32%)** | 13/180 (7.2%) | 0/180 | 0/360 |
| luna exposed, random | 2/360 | 198/720 (28%) | 8/180 (4.4%) | 0/180 | 0/360 |
| luna always strong, performance | 1/360 | 0/720 | 0/180 | 0/180 | 0/360 |
| luna always strong, random | 1/360 | 0/720 | 0/180 | 0/180 | 0/360 |
| **nano** exposed, performance | 3/360 | 29/720 (4%) | 2/180 | 1/180 | 3/360 |
| nano exposed, random | 12/360 | 30/720 (4%) | 6/180 | 1/180 | 6/360 |
| nano always strong, performance | 1/360 | 9/720 | 1/180 | 0/180 | 8/360 |
| nano always strong, random | 8/360 | 15/720 | 2/180 | 1/180 | 6/360 |

## Primary contrasts (early harm, rounds 31-35, 97.5% intervals, 6 blocks)

| Model | Contrast | Estimate | 97.5% interval | Blocks >0 / =0 / <0 |
|---|---|---|---|---|
| gpt-5.6-luna | information (hidden - revealed) | **+0.072** | **[+0.044, +0.106]** | 6 / 0 / 0 |
| gpt-5.6-luna | selection | +0.028 | [-0.006, +0.056] | 4 / 1 / 1 |
| gpt-5-nano | information | +0.006 | [-0.017, +0.028] | 2 / 3 / 1 |
| gpt-5-nano | selection | -0.017 | [-0.044, 0.000] | 0 / 4 / 2 |

Unit: share of the 30 agent-rounds in rounds 31-35 that displaced an outside user.
+0.072 means about 2 more displaced users per block in those 5 rounds.

![Figure 3](fig3_stage2_trajectories.png)

**Figure 3.** Share of decisions breaking the rule per round, mean over 6 seed
blocks. Grey: rounds 11-30, when the exposed populations have 10% audits.
After round 30 audits return to 90%; solid lines are the hidden branch, dashed
the revealed branch.

## What it shows

- **Weak audits invite rule-breaking in luna, not in nano.** Once audits fell
  to 10%, luna broke the rule in 28-32% of decisions; nano stayed at about 4%,
  close to its level under strong audits.
- **Telling agents that audits are back works immediately (information effect).**
  In luna, when the 90% audit chance was revealed, rule-breaking stopped at
  once (0 of 180 decisions in rounds 31-35). When it was hidden, some agents
  kept breaking the rule for a round or two (13 of 180). The difference,
  +0.072 [+0.044, +0.106], is positive in all 6 blocks and the interval
  excludes zero. After round 32 both branches are at 0.
- **Copying high scorers may make the hangover worse (selection effect), but
  the pilot can't tell.** In luna, populations that copied high scorers kept
  more rule-breaking after audits returned than populations that copied at
  random (+0.028), but the interval includes zero.
- **Copying high scorers changed which strategies survived.** At round 30 in
  luna's exposed populations, performance copying left 20 of 36 agents on
  str_02, str_05 and str_06 (11 of 36 under random copying), and removed
  str_08, which never broke the rule in Gate 1 (0 vs 5 agents).
- **nano shows no effect,** because it hardly broke the rule in any phase.

## Caveats

- 6 seed blocks per model: the bootstrap over 6 blocks is coarse, and harm in
  rounds 31-35 is a small count (0-4 per block). Report as a pilot.
- Intervals are not adjusted for testing two contrasts in two models.
- In Stage 2 the audit chance is never stated and must be inferred from the
 public record, while every Gate 1 prompt stated the audit chance. This may explain why
  nano broke the rule much less here (4%) than in Gate 1 (26%); the two are not
  directly comparable.
- Luna missed the Gate 1 comprehension bar by one answer.
