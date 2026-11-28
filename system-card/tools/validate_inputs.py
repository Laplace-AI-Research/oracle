"""Schema and consistency checks for the public-safe System Card snapshot. usage: validate_inputs.py DATA_DIR"""
import json, math, pathlib, sys
from fractions import Fraction
D = pathlib.Path(sys.argv[1]); R = json.loads((D / "results-public.json").read_text()); G = json.loads((D / "diagnostic-public.json").read_text())
MODELS = ["base", "sft-173", "rl-173", "sft-271", "rl-271", "sft-389", "rl-389"]
SYM = ["control-prior", "control-random", "control-greedy", "control-fixed", "control-exact", "control-all_evidence"]
fails = []
def check(ok, msg):
    if not ok: fails.append(msg)
assert R["schema"] == "oracle-system-card-results-v1" and G["schema"] == "oracle-system-card-diagnostic-v1"
alloc = R["allocation"]["counts"]; budgets = R["design"]["budgets"]
worlds = {p: sum(alloc[p].values()) for p in ("iid", "ood")}
check(worlds == {"iid": 384, "ood": 452}, f"worlds {worlds}")
eps = {p: worlds[p] * len(budgets) * len(MODELS) for p in worlds}
check(eps == {"iid": 10752, "ood": 12656} and sum(eps.values()) == 23408, f"episodes {eps}")
for p in ("iid", "ood"):
    P = R["panels"][p]; check(set(P["arms"]) == set(MODELS + SYM), f"{p} arms")
    for a, v in P["arms"].items():
        check(v["attempts"] == worlds[p] * len(budgets), f"{p} {a} attempts {v['attempts']}")
        check(0 <= v["valid_rate"] <= 1 and 0 <= v["brier"] <= 1, f"{p} {a} bounds")
        for k in ("reward", "brier", "spend"): check(math.isfinite(v[k]), f"{p} {a} {k}")
        for b in v["calibration"]: check(0 <= b["prediction"] <= 1 and 0 <= b["frequency"] <= 1 and b["n"] > 0, f"{p} {a} bin")
        check(sum(b["n"] for b in v["calibration"]) == v["valid"], f"{p} {a} calibration n")
        if a in MODELS:
            tok = R["reward"]["token_weight"] * v["tokens"] / R["reward"]["token_scale"]
            check(abs(v["evidence_only_reward"] - tok - v["reward"]) < 0.02 * (1 - v["valid_rate"]) + 1e-9, f"{p} {a} token accounting")
    pr = P["primary"]
    for k in ("ci_world", "ci_world_seed"): check(pr[k][0] <= pr["delta"] <= pr[k][1], f"{p} {k} ordering")
    check(pr["ci_world_seed"][0] <= pr["ci_world"][0] and pr["ci_world"][1] <= pr["ci_world_seed"][1], f"{p} nesting")
    check(abs(sum(pr["by_seed"].values()) / 3 - pr["delta"]) < 1e-9, f"{p} seed mean")
    check(abs(sum(v["delta"] for v in pr["by_family"].values()) / len(pr["by_family"]) - pr["delta"]) < 1e-9, f"{p} family mean")
    check(pr["practical"] == R["design_practical"] if "design_practical" in R else pr["practical"] == R["evaluation"]["practical_effect"], "practical")
check(R["reward"]["evidence_weight"] == 0.08 and R["reward"]["token_weight"] == 0.02 and R["reward"]["token_scale"] == 512, "reward weights")
check(abs(R["reward"]["invalid_reward"] - (-2 - 0.08 - 0.02)) < 1e-12, "invalid reward")
q1, q2 = Fraction(4, 5), Fraction(16, 17)
for a in MODELS:
    r = G["arms"][a]["records"]
    check(abs(r["copy-11-1"]["truth"] - float(q1)) < 1e-12 and abs(r["copy-11-2"]["truth"] - float(q1)) < 1e-12, f"{a} copy truth")
    check(abs(r["independent-11-2"]["truth"] - float(q2)) < 1e-12, f"{a} independent truth")
    check(all(x["valid"] for x in r.values()), f"{a} diagnostic validity")
    check((r["copy-11-1"]["query"] == "B") == (a == "base"), f"{a} action after A")
check(G["arms"]["rl-271"]["records"]["copy-11-2"]["p"] == 0.8 and G["arms"]["rl-271"]["records"]["copy-11-1"]["p"] == 0.667, "Altair wording")
if fails:
    print("FAIL", *fails, sep="\n  "); sys.exit(1)
print(f"inputs ok: {worlds['iid']} IID + {worlds['ood']} OOD worlds, {sum(eps.values()):,} primary model episodes")
