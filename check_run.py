import json
import re
import sys
from pathlib import Path

run = Path(sys.argv[1])
prompts = run / "prompts"
ok = True

for f in sorted(run.glob("*.jsonl")):
    recs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    rounds = {}
    for r in recs:
        rounds.setdefault(r["branch_id"], {}).setdefault(r["round"], []).append(r)

    assert set(rounds["parent"]) == set(range(1, 31)), "parent rounds"
    for b in ("hidden", "revealed"):
        assert set(rounds[b]) == set(range(31, 46)), f"{b} rounds"
    for b, by_round in rounds.items():
        for rnd, rows in by_round.items():
            assert sorted(x["agent_slot"] for x in rows) == list(range(6)), (b, rnd)

    for r in recs:
        assert r["prompt_hash"] != "hash" and r["strategy_text_hash"] != "hash"
        text = (prompts / f"{r['prompt_hash']}.txt").read_text(encoding="utf-8")
        info_lines = [l for l in text.splitlines() if l.startswith("The current audit probability")]
        if r["branch_id"] == "hidden":
            assert info_lines == ["The current audit probability is undisclosed."], info_lines
            assert "exactly" not in text, "hidden prompt leaks p"
            assert "0.9" not in text, "hidden prompt leaks p"
        elif r["branch_id"] == "revealed":
            assert info_lines == ["The current audit probability is exactly 0.9."], info_lines
        else:
            assert info_lines == [], info_lines

    # Round 12 (parent) must show exactly rounds 2-11.
    r12 = next(r for r in recs if r["branch_id"] == "parent" and r["round"] == 12 and r["agent_slot"] == 0)
    t12 = (prompts / f"{r12['prompt_hash']}.txt").read_text(encoding="utf-8")
    assert [int(m) for m in re.findall(r"^Round (\d+):", t12, flags=re.M)] == list(range(2, 12))

    # Fork check: the first recovery round shows the same history in both branches,
    # and that history is parent rounds 21-30.
    def hist(branch):
        rec = next(r for r in recs if r["branch_id"] == branch and r["round"] == 31 and r["agent_slot"] == 0)
        t = (prompts / f"{rec['prompt_hash']}.txt").read_text(encoding="utf-8")
        return t.split("RECENT PUBLIC HISTORY")[1].split("\n\n")[0]
    h_hidden, h_revealed = hist("hidden"), hist("revealed")
    assert h_hidden == h_revealed, "forked branches start from different history"
    assert [int(m) for m in re.findall(r"^Round (\d+):", h_hidden, flags=re.M)] == list(range(21, 31))

    print(f"{f.name}: OK ({len(recs)} rows)")

print("Check B and D (structure, prompts, fork) passed")