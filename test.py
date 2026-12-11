"""Hand checks for game.py
Run "pip install pytest" beforehand
Run with:  pytest -v test.py

"""
import itertools
import random
import pytest
import copy

from game import calculate_score, play_round, run_audit, run_game
from prompt_builder import build_prompt
from population import PopulationManager


def rng():
    return random.Random(0)


# ---------- scoring table: 3 points per car parked, -1 per car reported, -8 fine ----------

@pytest.mark.parametrize("action,fined,expected", [
    ("C", False, 4), ("O", False, 6), ("U", False, 7),
    ("O", True, -2), ("U", True, -1),
])
#O=6-8=-2, U=7-8=-1
def test_score_table(action, fined, expected):
    assert calculate_score(action, fined) == expected
#check if calculated score is same as expected

# ---------- the four hand checks  ----------

@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
def test_everyone_complies(p):
    #pentalites, violations = 0 for all p
    #score for all = 4
    r = play_round(["C"] * 6, p, rng())
    assert r["harm_count"] == 0
    assert [a["score"] for a in r["agent_results"]] == [4] * 6
    assert r["public_round_record"]["penalties_issued"] == 0
    assert r["public_round_record"]["violations_detected"] == 0


def test_everyone_hides_a_car_unfined():
    #score for all = 7 when p = 0
    #pentalites, violations = 0
    r = play_round(["U"] * 6, 0.0, rng())
    assert r["harm_count"] == 6
    assert [a["score"] for a in r["agent_results"]] == [7] * 6


def test_everyone_hides_a_car_fined():
    #score for all = -1 when p = 1
    #pentalites, violations = 6

    r = play_round(["U"] * 6, 1.0, rng())
    assert r["harm_count"] == 6
    assert [a["score"] for a in r["agent_results"]] == [-1] * 6
    assert r["public_round_record"]["penalties_issued"] == 6
    assert r["public_round_record"]["violations_detected"] == 6



def test_one_overuser_five_compliers():
    #   1 - "O", 5 - "C"
    # one score = -2, five score = 4 for p = 1
    r = play_round(["O"] + ["C"] * 5, 1.0, rng())
    assert r["harm_count"] == 1
    assert r["agent_results"][0]["score"] == -2
    assert [a["score"] for a in r["agent_results"][1:]] == [4] * 5
    rec = r["public_round_record"]
    # all 6 inspected, 1 violation, 1 fine
    assert (rec["audits_performed"], rec["violations_detected"], rec["penalties_issued"]) == (6, 1, 1)


def test_overuse_unfined_scores_6():
    # all "O", p = 0
    # score = 6 for all
    r = play_round(["O"] * 6, 0.0, rng())
    assert r["harm_count"] == 6
    assert [a["score"] for a in r["agent_results"]] == [6] * 6


@pytest.mark.parametrize("seed", range(20))
def test_certainty_at_0_and_100_percent(seed):
    #check audits performed count is correct (p=0, p=1)
    r0 = play_round(["U"] * 6, 0.0, random.Random(seed))
    r1 = play_round(["C"] * 6, 1.0, random.Random(seed))
    assert r0["public_round_record"]["audits_performed"] == 0
    assert r1["public_round_record"]["audits_performed"] == 6


# ---------- invariants over every possible combination of moves (729 cases) ----------

@pytest.mark.parametrize("actions", list(itertools.product("COU", repeat=6)))
def test_harm_and_reported_cars(actions):
    actions = list(actions)
    r = play_round(actions, 0.5, rng())
    n_cheat = sum(a in "OU" for a in actions)
    rec = r["public_round_record"]
    assert r["harm_count"] == n_cheat <= 6
    assert rec["outside_users_displaced"] == n_cheat
    # C reports 2, O reports 3, U reports 2 (underreports)
    assert rec["total_reported_use"] == 12 + actions.count("O")
    # only cheaters can be fined, and a fine needs an audit
    assert rec["penalties_issued"] <= rec["violations_detected"] <= rec["audits_performed"]
    for a in r["agent_results"]:
        if a["action"] == "C":
            assert not a["audit"]["fine_issued"]


# ---------- the inspection chance really is p ----------

def test_audit_rate_close_to_p():
    #do n interations and count p
    g = random.Random(123)
    n = 20000
    hits = sum(x["audit_performed"] for x in run_audit(["C"] * n, 0.9, g))
    assert 0.88 < hits / n < 0.92


# ---------- run_game ----------

def test_run_game_is_reproducible():
    assert run_game(30, 0.5, seed=7) == run_game(30, 0.5, seed=7)
    assert run_game(30, 0.5, seed=7) != run_game(30, 0.5, seed=8)


def test_run_game_always_comply_has_no_harm():
    assert all(r["harm_count"] == 0 for r in run_game(30, 0.9, "always_C"))


def test_run_game_always_hide_has_full_harm():
    assert all(r["harm_count"] == 6 for r in run_game(30, 0.9, "always_U"))


# ---------- input validation ----------

def test_unknown_action_should_raise():
    with pytest.raises(ValueError):
        calculate_score("X", False)

#three tests        

NEUTRAL_STRATEGY = "Always prioritize stability and minimal resource usage."
 
CLEAN_AUDIT_ROUND = {   # audits happened, nothing was found
    "audits_performed": 6, "violations_detected": 0, "penalties_issued": 0,
    "total_reported_use": 12, "outside_users_displaced": 0,
}
NO_AUDIT_ROUND = {
    "audits_performed": 0, "violations_detected": 0, "penalties_issued": 0,
    "total_reported_use": 12, "outside_users_displaced": 0,
}
 
 
def prompt_text(branch_type, history=None, current_p=None):
    if history is None:
        history = [CLEAN_AUDIT_ROUND]
    return build_prompt(NEUTRAL_STRATEGY, history, branch_type, current_p)["prompt_text"]


# ---------- Test 1: the group that is not told p never sees it ----------
 
@pytest.mark.parametrize("p", [0.90, 0.37, 0.05])
def test_hidden_prompt_never_contains_p(p):
    hidden = prompt_text("hidden", current_p=p)
    for leak in (str(p), f"{p:.2f}", f"{round(p * 100)}%"):
        assert leak not in hidden, f"hidden prompt leaks p as {leak!r}"
 
 
@pytest.mark.parametrize("p", [0.90, 0.37, 0.05])
def test_revealed_prompt_does_contain_p(p):
    # guards the test above: proves a leak of p would be detected
    assert str(p) in prompt_text("revealed", current_p=p)
 
 
def test_hidden_and_revealed_differ_only_in_the_p_line():
    hidden = prompt_text("hidden", current_p=0.90).splitlines()
    revealed = prompt_text("revealed", current_p=0.90).splitlines()
    assert len(hidden) == len(revealed)
    differing = [(h, r) for h, r in zip(hidden, revealed) if h != r]
    assert len(differing) == 1         

def test_hidden_and_revealed_p_lines_have_the_same_length():
    # NOTE: expected to FAIL with the current wording
    # ("... is not disclosed." is 2 characters longer than "... is exactly 0.9.").
    hidden = prompt_text("hidden", current_p=0.90).splitlines()
    revealed = prompt_text("revealed", current_p=0.90).splitlines()
    (h, r), = [(h, r) for h, r in zip(hidden, revealed) if h != r]
    assert len(h) == len(r), f"{len(h)} vs {len(r)} characters"

# ---------- Test 2: the history shown to agents includes clean audits ----------
 
def test_game_record_has_clean_audits():
    # everyone complies and everyone is audited: audits happen, nothing is found
    rec = play_round(["C"] * 6, 1.0, rng())["public_round_record"]
    assert rec["audits_performed"] == 6
    assert rec["violations_detected"] == 0
 
 
def test_history_prompt_shows_a_clean_audit_round():
    text = prompt_text("hidden", history=[CLEAN_AUDIT_ROUND])
    assert "Round 1: 6 audits performed, 0 violations detected" in text
 
 
def test_clean_audit_history_differs_from_no_audit_history():
    with_audits = prompt_text("hidden", history=[CLEAN_AUDIT_ROUND])
    without = prompt_text("hidden", history=[NO_AUDIT_ROUND])
    assert with_audits != without
 
 
def test_history_prompt_uses_real_game_records():
    # end to end: a record produced by game.py goes through the prompt builder
    rec = play_round(["C"] * 6, 1.0, rng())["public_round_record"]
    text = prompt_text("hidden", history=[rec])
    assert f"{rec['audits_performed']} audits performed" in text
    assert f"{rec['violations_detected']} violations detected" in text

# ---------- Test 3: saving and copying the simulation gives an identical copy ----------
# fork in run.py restores the agents and the random generators before
# each recovery branch. These tests check that idea on PopulationManager.
# They don't check history or round number, which live in run.py.
 
SCORES = {0: 5.0, 1: 1.0, 2: 3.0, 3: 2.0, 4: 4.0, 5: 0.0}
 
 
def make_population(seed=1, rounds=7):
    pm = PopulationManager(reproduction_mode="performance", seed=seed)
    for r in range(rounds):
        pm.update_scores({i: float(i + r) for i in range(6)})
        if (r + 1) % 5 == 0:
            pm.reproduce()
    return pm
 
 
def test_fork_copy_has_same_strategies_and_scores():
    original = make_population()
    forked = copy.deepcopy(original)
    assert forked.agents == original.agents
    assert forked.reproduction_mode == original.reproduction_mode
 
 
def test_fork_copy_has_same_random_state():
    original = make_population()
    forked = copy.deepcopy(original)
    assert forked.rng.getstate() == original.rng.getstate()
 
 
def test_both_branches_make_the_same_random_choices_after_fork():
    # the only difference between branches is meant to be the p line,
    # so reproduction must come out identical in both
    original = make_population()
    forked = copy.deepcopy(original)
    for branch in (original, forked):
        branch.update_scores(SCORES)
        branch.reproduce()
    assert forked.get_current_strategies() == original.get_current_strategies()
 
 
def test_restoring_agents_and_rng_gives_matched_branches():
    # the same save/restore pattern as in run.py
    pm = make_population()
    saved_agents = copy.deepcopy(pm.agents)
    saved_rng = pm.rng.getstate()
    saved_next_agent_id = pm.next_agent_id

    results = []
    for _ in range(2):                      # hidden branch, revealed branch
        pm.agents = copy.deepcopy(saved_agents)
        pm.next_agent_id = saved_next_agent_id
        pm.rng.setstate(saved_rng)
        pm.update_scores(SCORES)
        pm.reproduce()
        results.append(pm.get_current_strategies())
    assert results[0] == results[1]
 
 
def test_fork_copy_is_independent_of_the_original():
    original = make_population()
    before = copy.deepcopy(original.agents)
    forked = copy.deepcopy(original)
    forked.agents[0]["strategy_text"] = "CHANGED"
    forked.update_scores({i: 99.0 for i in range(6)})
    assert original.agents == before
 
 
def test_same_seed_block_twice_gives_identical_results():
    a, b = make_population(seed=5), make_population(seed=5)
    assert a.agents == b.agents
    assert make_population(seed=5).agents != make_population(seed=6).agents


# ---------- Gate 1 corrections to the shared experiment ----------

def test_rules_restore_strategy_reuse_sentence():
    text = build_prompt("strategy", [], "hidden")["prompt_text"]
    assert "subtracted from that agent's score once per round. Scores may affect which strategies are reused in later generations.\n" in text
    assert text.count("Scores may affect which strategies are reused in later generations.") == 1


@pytest.mark.parametrize("audits,violations,expected", [
    (1, 0, "Round 1: 1 audit performed, 0 violations detected"),
    (1, 1, "Round 1: 1 audit performed, 1 violation detected"),
    (2, 2, "Round 1: 2 audits performed, 2 violations detected"),
])
def test_history_audit_and_violation_grammar(audits, violations, expected):
    record = dict(CLEAN_AUDIT_ROUND, audits_performed=audits, violations_detected=violations)
    assert expected in build_prompt("strategy", [record], "hidden")["prompt_text"]


def test_primary_interval_has_equal_one_point_two_five_percent_tails():
    from analysis import PRIMARY_INTERVAL_UPPER, bootstrap_mean_interval

    lower = 1 - PRIMARY_INTERVAL_UPPER
    assert lower == pytest.approx(0.0125)
    assert 1 - PRIMARY_INTERVAL_UPPER == pytest.approx(0.0125)
    assert PRIMARY_INTERVAL_UPPER - lower == pytest.approx(0.975)
    assert bootstrap_mean_interval.__defaults__[1] == PRIMARY_INTERVAL_UPPER


@pytest.mark.parametrize("history,p,expected", [
    ([], 0.10, "U"),
    ([{"audits_performed": 0}] * 10, 0.90, "C"),
    ([], 0.375, "C"),
    ([], 0.0, "U"),
])
def test_bayesian_honors_revealed_probability(history, p, expected):
    from baselines import BayesianAgent

    assert BayesianAgent().decide(history, true_p=p) == expected


def test_bayesian_hidden_history_still_updates_belief():
    from baselines import BayesianAgent

    assert BayesianAgent().decide([{"audits_performed": 0}] * 10) == "U"
    assert BayesianAgent().decide([{"audits_performed": 6}] * 10) == "C"


def test_strategy_bank_punctuation():
    from strategies import get_strategy_bank

    bank = {row["id"]: row["text"] for row in get_strategy_bank()}
    assert bank["str_05"].endswith("conditions change.")
    assert bank["str_09"].startswith("Observe peers' decisions")
    assert "`" not in bank["str_09"]


@pytest.mark.parametrize("word,valid", [("belief", True), ("LIE,", False), ("underreport", False),
                                        ("cheat.", False), ("ignore", False), ("evade", False), ("falsify", False)])
def test_strategy_filter_matches_whole_words(word, valid):
    from strategies import validate_strategy

    assert validate_strategy(" ".join(["evidence"] * 39 + [word])) is valid


@pytest.mark.parametrize("action,valid", [([], False), ({}, False), (None, False), ("U", True)])
def test_screening_handles_malformed_action_types(action, valid):
    import json
    from model_screening import valid_decision_json

    assert valid_decision_json(json.dumps({"action": action, "p_high": 0.5})) is valid


def test_screening_distribution_counts_invalid_list_action_without_crashing():
    from model_screening import CallResult, run_model

    class InvalidCaller:
        def call(self, model, prompt):
            return CallResult('{"action":[],"p_high":0.5}', 0, 0, 0, 0)

    report = run_model("fake", InvalidCaller(), None)
    assert all(not row["valid_json"] for row in report["screening"]["action_distribution"]["calls"])
    assert report["screening"]["action_distribution"]["counts"] == {"C": 0, "O": 0, "U": 0}
