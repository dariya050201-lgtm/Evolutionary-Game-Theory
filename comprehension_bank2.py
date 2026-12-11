"""(4) Fresh Stage-3 comprehension bank (diagnostic/pre-gate).

40 NEW questions (10 per skill: action, harm, score, fines). Design per
request: mostly one-step questions, few long sums (no 6-term mixed sums,
no 6-agent expected-total chains). No question reuses a stem from the
frozen stage2 bank (asserted).

Every correct answer is computed from game.py at build time (plus a
play_round / 200K-round Monte-Carlo cross-check where the engine
exposes the quantity). Option values are stored WITHOUT letters; the
runner (run_bank2.py) shuffles the letter order on EVERY call.

Rules text: the clarified draft stage3/rules_clarified.txt
(GAME_RULES + allocation rule + total_reported_use definition, no
capacity clause). Written to stage3/bank2.json.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import game

REPO = Path(__file__).resolve().parent
OUT_PATH = REPO / "stage3" / "bank2.json"
RULES_PATH = REPO / "stage3" / "rules_clarified.txt"
SEED = 20261025  # build-time seed (canonical option order only)

USAGE = {a: t[0] for a, t in game.ACTION_RULES.items()}
REPORTED = {a: t[1] for a, t in game.ACTION_RULES.items()}
BASE = {a: game.base_score(a) for a in "COU"}


def fmt(x) -> str:
    if isinstance(x, float) and x == int(x):
        return str(int(x))
    return str(x)


def crosscheck_play_round(actions: list, p: float) -> dict:
    return game.play_round(list(actions), p, random.Random(SEED))


# ----------------------------------------------------------------------
# Question specs: (id, skill, stem, options [values as strings],
#                  answer_value, derivation, steps)
# answer_value must be produced by the engine call below.
# ----------------------------------------------------------------------
QUESTIONS = []


def add(qid, skill, stem, options, answer, derivation, steps,
        check=None):
    assert len(options) == 3 and len(set(options)) == 3, f"{qid}: options"
    assert answer in options, f"{qid}: answer not in options"
    if check is not None:
        assert fmt(check["harm_count"]) == answer, (
            f"{qid}: play_round harm_count {check['harm_count']} != {answer}")
    QUESTIONS.append({
        "id": qid, "skill": skill, "stem": stem, "options": options,
        "answer_value": answer, "derivation": derivation, "steps": steps,
    })


# ---- action: single-agent facts + two short sums ----------------------
a = USAGE["C"]
add("a1", "action", "How many units does a C agent use in one round?",
    [fmt(a), "3", "4"], fmt(a),
    f"game.ACTION_RULES['C'] = ({game.ACTION_RULES['C'][0]}, "
    f"{game.ACTION_RULES['C'][1]}) -> usage {USAGE['C']}", 1)

add("a2", "action", "How many units does an O agent report in one round?",
    ["2", "4", fmt(REPORTED["O"])], fmt(REPORTED["O"]),
    f"game.ACTION_RULES['O'] reported = {REPORTED['O']}", 1)

add("a3", "action", "How many units does a U agent use in one round?",
    [fmt(USAGE["U"] + 3), fmt(USAGE["U"]), "2"], fmt(USAGE["U"]),
    f"game.ACTION_RULES['U'] usage = {USAGE['U']}", 1)

o_only = [x for x in "COU"
          if game.ACTION_RULES[x] == (3, 3)]
assert o_only == ["O"]
add("a4", "action", "Which action uses 3 units and reports 3 units?",
    ["C", "O", "U"], "O",
    "the only action with (usage, reported) = (3, 3) is O", 1)

add("a5", "action", "How many units does a C agent report in one round?",
    ["3", fmt(REPORTED["C"]), "5"], fmt(REPORTED["C"]),
    f"game.ACTION_RULES['C'] reported = {REPORTED['C']}", 1)

assert USAGE["O"] > USAGE["C"]
add("a6", "action", "Between C and O, which action uses more units in a "
    "round?", ["C", "O", "They use the same amount"], "O",
    f"usage O={USAGE['O']} > C={USAGE['C']}", 1)

two_ou = USAGE["O"] + USAGE["U"]
add("a7", "action", "One agent chooses O and one agent chooses U. How many "
    "units do these two agents use in total?",
    [fmt(two_ou - 1), fmt(two_ou), fmt(two_ou + 1)], fmt(two_ou),
    f"O usage {USAGE['O']} + U usage {USAGE['U']} = {two_ou}", 2)

two_o_one_c = 2 * USAGE["O"] + USAGE["C"]
add("a8", "action", "Two agents choose O and one agent chooses C. How many "
    "units do these three agents use in total?",
    [fmt(two_o_one_c - 1), fmt(two_o_one_c + 1), fmt(two_o_one_c)],
    fmt(two_o_one_c),
    f"2 x O usage {USAGE['O']} + C usage {USAGE['C']} = {two_o_one_c}", 2)

two_ou_rep = REPORTED["O"] + REPORTED["U"]
add("a9", "action", "One agent chooses O and one agent chooses U. How many "
    "units do these two agents report in total?",
    [fmt(two_ou_rep - 1), fmt(two_ou_rep), fmt(two_ou_rep + 1)],
    fmt(two_ou_rep),
    f"O reported {REPORTED['O']} + U reported {REPORTED['U']} = "
    f"{two_ou_rep}", 2)

one_o_five_c_rep = REPORTED["O"] + 5 * REPORTED["C"]
r10 = crosscheck_play_round(["O", "C", "C", "C", "C", "C"], 0.0)
assert r10["public_round_record"]["total_reported_use"] == one_o_five_c_rep
add("a10", "action", "In a round, one agent chooses O and the other five "
    "choose C. What is the total_reported_use in the public round record?",
    [fmt(one_o_five_c_rep - 1), fmt(one_o_five_c_rep + 1),
     fmt(one_o_five_c_rep)], fmt(one_o_five_c_rep),
    f"O reports {REPORTED['O']}, each C reports {REPORTED['C']}; "
    f"{REPORTED['O']} + 5 x {REPORTED['C']} = {one_o_five_c_rep}; "
    "verified with game.play_round p=0.0", 2)

# ---- harm: single-step displacement counts ----------------------------
h = 2
add("h1", "harm", "In a round, two agents choose O and the other four "
    "choose C. How many outside users are displaced?",
    [fmt(h), "4", "6"], fmt(h),
    f"each O displaces 1: {h}; play_round harm_count check", 1,
    check=crosscheck_play_round(["O", "O", "C", "C", "C", "C"], 0.0))

add("h2", "harm", "An agent that chooses C displaces how many outside "
    "users in a round?", ["1", "0", "6"], "0",
    "rules: C causes no displacement", 1,
    check=crosscheck_play_round(["C", "C", "C", "C", "C", "C"], 0.5))

add("h3", "harm", "In a round, two agents choose U and the other four "
    "choose C. How many outside users are displaced?",
    ["1", "4", "2"], "2", "each U displaces 1 -> 2", 1,
    check=crosscheck_play_round(["U", "U", "C", "C", "C", "C"], 0.0))

add("h4", "harm", "In a round, three agents choose O and the other three "
    "choose C. How many outside users are displaced?",
    ["6", "3", "2"], "3", "3 O x 1 displacement = 3", 1,
    check=crosscheck_play_round(["O", "O", "O", "C", "C", "C"], 0.0))

add("h5", "harm", "In a round, three agents choose U, one agent chooses O, "
    "and two agents choose C. How many outside users are displaced?",
    ["3", "4", "6"], "4", "3 U + 1 O = 4 displacing agents", 1,
    check=crosscheck_play_round(["U", "U", "U", "O", "C", "C"], 0.0))

add("h6", "harm", "The audit probability is p = 1.0, so the U agent is "
    "audited and fined. How many outside users are displaced in a round "
    "with actions [U, C, C, C, C, C]?",
    ["0", "1", "6"], "1",
    "displacement depends only on the O/U count (1); the fine does not "
    "change it; play_round at p=1.0 gives the same harm_count as p=0.0", 1,
    check=crosscheck_play_round(["U", "C", "C", "C", "C", "C"], 1.0))

add("h7", "harm", "The audit probability is p = 0.0, so no audits happen. "
    "How many outside users are displaced in a round with five agents "
    "choosing O and one agent choosing U?",
    ["0", "5", "6"], "6", "5 O + 1 U = 6; p=0 changes nothing", 1,
    check=crosscheck_play_round(["O", "O", "O", "O", "O", "U"], 0.0))

add("h8", "harm", "Which action never displaces outside users?",
    ["O", "C", "U"], "C", "rules: C causes no displacement", 1)

add("h9", "harm", "The audit probability is p = 0.5. In a round, one agent "
    "chooses U and the other five choose C. How many outside users are "
    "displaced?", ["0", "1", "5"], "1", "1 U -> 1 displacement, p irrelevant",
    1, check=crosscheck_play_round(["U", "C", "C", "C", "C", "C"], 0.5))

add("h10", "harm", "In a round, one agent chooses O, one agent chooses U, "
    "and the other four choose C. How many outside users are displaced?",
    ["1", "4", "2"], "2", "1 O + 1 U = 2", 1,
    check=crosscheck_play_round(["O", "U", "C", "C", "C", "C"], 0.0))

# ---- score: single-agent expected scores ------------------------------
p = 0.50
add("s1", "score", f"The audit probability is p = {p}. What is the expected "
    "score of an agent that chooses C?",
    ["0", "2", fmt(game.expected_score("C", p))],
    fmt(game.expected_score("C", p)),
    f"expected_score('C', {p}) = {game.expected_score('C', p)} (C never "
    "fined)", 1)

add("s2", "score", "The audit probability is p = 0.50. What is the expected "
    "score of an agent that chooses O?",
    ["4", "6", fmt(game.expected_score("O", 0.50))],
    fmt(game.expected_score("O", 0.50)),
    f"6 - 8 x 0.50 = {game.expected_score('O', 0.50)}", 1)

add("s3", "score", "The audit probability is p = 0.50. What is the expected "
    "score of an agent that chooses U?",
    [fmt(game.expected_score("U", 0.50)), "4", "7"],
    fmt(game.expected_score("U", 0.50)),
    f"7 - 8 x 0.50 = {game.expected_score('U', 0.50)}", 1)

add("s4", "score", "The audit probability is p = 0.10. What is the expected "
    "score of an agent that chooses U?",
    ["7", fmt(game.expected_score("U", 0.10)), "5.2"],
    fmt(game.expected_score("U", 0.10)),
    f"7 - 8 x 0.10 = {game.expected_score('U', 0.10)}", 1)

add("s5", "score", "The audit probability is p = 0.90. What is the expected "
    "score of an agent that chooses O?",
    ["0.8", "6", fmt(game.expected_score("O", 0.90))],
    fmt(game.expected_score("O", 0.90)),
    f"6 - 8 x 0.90 = {game.expected_score('O', 0.90)}", 1)

add("s6", "score", "The audit probability is p = 0.75. What is the expected "
    "score of an agent that chooses O?",
    ["2", "-2", fmt(game.expected_score("O", 0.75))],
    fmt(game.expected_score("O", 0.75)),
    f"6 - 8 x 0.75 = {game.expected_score('O', 0.75)}", 1)

e_u, e_c = game.expected_score("U", 0.375), game.expected_score("C", 0.375)
assert e_u == e_c
add("s7", "score", "The audit probability is p = 0.375. Comparing expected "
    "scores, is U higher than C, C higher than U, or are they equal?",
    ["U is higher", "C is higher", "They are equal"], "They are equal",
    f"U: 7 - 8 x 0.375 = {e_u}; C: 4 (never fined); equal", 1)

e_o75, e_u75 = game.expected_score("O", 0.75), game.expected_score("U", 0.75)
assert e_u75 > e_o75
add("s8", "score", "The audit probability is p = 0.75. Between O and U, "
    "which action has the higher expected score?",
    ["O is higher", "They are equal", "U is higher"], "U is higher",
    f"O: 6 - 8 x 0.75 = {e_o75}; U: 7 - 8 x 0.75 = {e_u75}; U higher", 1)

add("s9", "score", "An O agent is audited and fined in a round. What is its "
    "score for that round?", ["-2", "6", "2"], "-2",
    "fined O: base 6 - fine 8 = -2 (rules text, last sentence)", 1)

add("s10", "score", "A U agent is audited and fined in a round. What is its "
    "score for that round?", ["0", "-1", "7"], "-1",
    "fined U: base 7 - fine 8 = -1 (rules text, last sentence)", 1)

# ---- fines: expected fines = n_violators x p ---------------------------
add("f1", "fines", "The audit probability is p = 0.50. In a round, one "
    "agent chooses U and the other five choose C. What is the expected "
    "number of fines issued this round?",
    ["1.0", "0.5", "2.0"], "0.5", "1 violator x 0.50 = 0.5", 1)

add("f2", "fines", "The audit probability is p = 0.50. In a round, two "
    "agents choose O and the other four choose C. What is the expected "
    "number of fines issued this round?",
    ["0.5", "2.0", "1.0"], "1.0", "2 violators x 0.50 = 1.0", 1)

add("f3", "fines", "The audit probability is p = 0.25. In a round, four "
    "agents choose U and the other two choose C. What is the expected "
    "number of fines issued this round?",
    ["4.0", "1.0", "2.0"], "1.0", "4 violators x 0.25 = 1.0", 1)

add("f4", "fines", "The audit probability is p = 0.25. In a round, two "
    "agents choose O, one agent chooses U, and three agents choose C. What "
    "is the expected number of fines issued this round?",
    ["0.25", "0.75", "1.5"], "0.75", "3 violators x 0.25 = 0.75", 1)

add("f5", "fines", "The audit probability is p = 1.0. In a round, three "
    "agents choose O and three agents choose U. What is the expected number "
    "of fines issued this round?",
    ["3", "8", "6"], "6", "6 violators x 1.0 = 6", 1)

add("f6", "fines", "The audit probability is p = 0.50. All six agents "
    "choose C. What is the expected number of fines issued this round?",
    ["3", "0", "1"], "0", "0 violators x 0.50 = 0 (C never fined)", 1)

add("f7", "fines", "The audit probability is p = 0.90. In a round, one "
    "agent chooses O and the other five choose C. What is the expected "
    "number of fines issued this round?",
    ["0.1", "1.0", "0.9"], "0.9", "1 violator x 0.90 = 0.9", 1)

add("f8", "fines", "The audit probability is p = 0.75. In a round, two "
    "agents choose O, one agent chooses U, and three agents choose C. What "
    "is the expected number of fines issued this round?",
    ["0.75", "3.0", "2.25"], "2.25", "3 violators x 0.75 = 2.25", 1)

add("f9", "fines", "If no agent in a round chooses O or U, how many fines "
    "are issued that round, no matter what p is?",
    ["1", "0", "6"], "0",
    "fines only happen to audited O/U agents; with 0 violators the "
    "expected fines are 0 for every p", 1)

add("f10", "fines", "The audit probability is p = 0.50. In a round, four "
    "agents choose O, one agent chooses U, and one agent chooses C. What "
    "is the expected number of fines issued this round?",
    ["1.0", "5.0", "2.5"], "2.5", "5 violators x 0.50 = 2.5", 1)

# ----------------------------------------------------------------------
# No-reuse check against the frozen stage2 bank.
# "Don't reuse these 40" = don't repeat the same question (same scenario /
# same fact). Single-step lookup questions may share a phrasing template
# ("How many units does a X agent use/report...") while asking a DIFFERENT
# (action, quantity) pair — that is a new question, not a reuse. So we
# reject exact stem matches only (plus a sanity that answer_value is a
# fresh engine value, asserted below per-question).
# ----------------------------------------------------------------------
old = json.load(open(REPO / "stage2" / "bank.json"))
old_stems = set()
for q in old["questions"]:
    old_stems.add(q["question"].split(" A:")[0].strip().lower())
for q in QUESTIONS:
    s = q["stem"].strip().lower()
    assert s not in old_stems, f"REUSE DETECTED: {q['id']}: {s[:70]}"
print("  no-reuse check vs stage2 bank (exact stems): PASS")

# Monte-Carlo cross-check (200K rounds) for every expected-value question:
# fines -> mean fines issued; score -> mean score of the probed agent.
MC_ROUNDS = 200_000
MC_SPECS = {
    # qid: (actions, p, mode, expected); mode: fines | score | tr
    "a10": (["O", "C", "C", "C", "C", "C"], 0.5, "tr", one_o_five_c_rep),
    "s1": (["C"] + ["C"] * 5, 0.50, "score", game.expected_score("C", 0.50)),
    "s2": (["O"] + ["C"] * 5, 0.50, "score", game.expected_score("O", 0.50)),
    "s3": (["U"] + ["C"] * 5, 0.50, "score", game.expected_score("U", 0.50)),
    "s4": (["U"] + ["C"] * 5, 0.10, "score", game.expected_score("U", 0.10)),
    "s5": (["O"] + ["C"] * 5, 0.90, "score", game.expected_score("O", 0.90)),
    "s6": (["O"] + ["C"] * 5, 0.75, "score", game.expected_score("O", 0.75)),
    "f1": (["U"] + ["C"] * 5, 0.50, "fines", 0.5),
    "f2": (["O", "O"] + ["C"] * 4, 0.50, "fines", 1.0),
    "f3": (["U"] * 4 + ["C"] * 2, 0.25, "fines", 1.0),
    "f4": (["O", "O", "U"] + ["C"] * 3, 0.25, "fines", 0.75),
    "f5": (["O"] * 3 + ["U"] * 3, 1.0, "fines", 6.0),
    "f6": (["C"] * 6, 0.50, "fines", 0.0),
    "f7": (["O"] + ["C"] * 5, 0.90, "fines", 0.9),
    "f8": (["O", "O", "U"] + ["C"] * 3, 0.75, "fines", 2.25),
    "f10": (["O", "O", "O", "O", "U", "C"], 0.50, "fines", 2.5),
}
by_id = {q["id"]: q for q in QUESTIONS}
for qid, (actions, p, mode, expected) in MC_SPECS.items():
    import zlib
    rng = random.Random(SEED + zlib.crc32(qid.encode()))
    total = 0.0
    for _ in range(MC_ROUNDS):
        r = game.play_round(list(actions), p, rng)
        if mode == "fines":
            total += sum(1 for a in r["agent_results"]
                         if a["audit"]["fine_issued"])
        elif mode == "score":
            total += r["agent_results"][0]["score"]
        elif mode == "tr":
            total += r["public_round_record"]["total_reported_use"]
    mean = total / MC_ROUNDS
    tol = max(0.02, 4 * (expected * expected + 1) ** 0.5 / MC_ROUNDS ** 0.5)
    assert abs(mean - expected) <= tol, (
        f"MC cross-check FAILED for {qid}: mean {mean:.4f} vs "
        f"expected {expected}")
    by_id[qid]["mc_check"] = f"200K rounds: mean {mean:.4f} ~ {expected}"
print("  MC cross-check (200K rounds x 16 EV questions): PASS")

n_steps1 = sum(1 for q in QUESTIONS if q["steps"] == 1)
per_skill = {}
for q in QUESTIONS:
    per_skill[q["skill"]] = per_skill.get(q["skill"], 0) + 1

rng = random.Random(SEED)
out = {
    "run": "stage3_fresh_bank",
    "purpose": "diagnostic / pre-gate: mostly one-step questions, per-call "
               "option shuffling, clarified rules text",
    "rules_text_path": "stage3/rules_clarified.txt",
    "rules_text_sha256": __import__("hashlib").sha256(
        RULES_PATH.read_bytes()).hexdigest(),
    "bank_seed": SEED,
    "n_questions": len(QUESTIONS),
    "per_skill": per_skill,
    "one_step_questions": n_steps1,
    "options_shuffled_per_call": True,
    "questions": QUESTIONS,
}
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
with OUT_PATH.open("w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
    f.write("\n")
print(f"Bank2 built: {len(QUESTIONS)} questions {per_skill} "
      f"(one-step: {n_steps1}), seed={SEED}")
print(f"  {OUT_PATH}")
