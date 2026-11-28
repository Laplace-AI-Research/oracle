"""Write Markdown tables for the System Card from the public-safe snapshot. usage: build_tables.py DATA_DIR OUT_DIR"""
import json, pathlib, sys
DATA, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((DATA / "results-public.json").read_text()); D = json.loads((DATA / "diagnostic-public.json").read_text())
N = R["arm_names"]; MODELS = ["base", "sft-173", "rl-173", "sft-271", "rl-271", "sft-389", "rl-389"]
SYM = ["control-prior", "control-random", "control-greedy", "control-fixed", "control-exact"]
f5 = lambda x: f"{x:+.5f}".replace("+", "") if x < 0 else f"{x:.5f}"
sgn = lambda x: f"{x:+.5f}".replace("-", "−")
num = lambda x, d=5: f"{x:.{d}f}".replace("-", "−")
def write(name, head, rows, align):
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join(align) + " |"] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    (OUT / f"{name}.md").write_text("\n".join(out) + "\n")

def arm_table(panel, name):
    A = R["panels"][panel]["arms"]; rows = []
    for a in MODELS + SYM + ["control-all_evidence"]:
        v = A[a]; model = a in MODELS
        rows.append([{"base": "Base model", "control-all_evidence": "All evidence"}.get(a, N[a]), f"{v['attempts']:,}", f"{100 * v['valid_rate']:.1f}%", num(v["reward"]),
                     num(v["evidence_only_reward"]) if model else num(v["reward"]), num(v["brier"]), f"{v['spend']:.3f}",
                     f"{v['tokens']:.1f}" if model else "n/a"])
    write(name, ["Arm", "Episodes", "Valid", "Net reward", "Evidence-only", "Brier", "Credits", "Output tokens"], rows,
          ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"])
arm_table("ood", "tbl-ood-arms"); arm_table("iid", "tbl-iid-arms")

P = R["panels"]
def pr(panel):
    p = P[panel]["primary"]; return p
rows = []
for panel, lab in (("ood", "Structural OOD"), ("iid", "IID")):
    p = pr(panel); rows.append([lab, sgn(p["delta"]), f"[{sgn(p['ci_world_seed'][0])}, {sgn(p['ci_world_seed'][1])}]", f"[{sgn(p['ci_world'][0])}, {sgn(p['ci_world'][1])}]"])
write("tbl-primary", ["Panel", "RL − SFT", "95% world-and-seed", "95% world-only"], rows, ["---", "---:", "---:", "---:"])

rows = []
for seed, s, r in (("173", "Lyra", "Vega"), ("271", "Aquila", "Altair"), ("389", "Cygnus", "Deneb")):
    rows.append([f"{s} to {r}", seed, sgn(P["iid"]["primary"]["by_seed"][seed]), sgn(P["ood"]["primary"]["by_seed"][seed])])
write("tbl-pairs", ["Pair", "Seed", "IID change", "Structural OOD change"], rows, ["---", "---:", "---:", "---:"])

rows = []
for fam, v in P["ood"]["primary"]["by_family"].items():
    rows.append([fam.capitalize(), v["worlds"], sgn(v["delta"]), f"[{sgn(v['ci'][0])}, {sgn(v['ci'][1])}]"])
for fam, v in P["iid"]["primary"]["by_family"].items():
    rows.append([fam.capitalize() + " (IID)", v["worlds"], sgn(v["delta"]), f"[{sgn(v['ci'][0])}, {sgn(v['ci'][1])}]"])
write("tbl-families", ["Family", "Worlds", "RL − SFT", "95% world-only"], rows, ["---", "---:", "---:", "---:"])

rows = []
for a in MODELS[1:] + ["control-prior", "control-exact"]:
    bb = P["ood"]["by_budget"][a]
    rows.append([N[a]] + [num(bb[b]["reward"]) for b in ("0", "2", "4", "8")] + [" / ".join(f"{bb[b]['spend']:.2f}" for b in ("2", "4", "8"))])
write("tbl-budgets", ["Arm", "Budget 0", "Budget 2", "Budget 4", "Budget 8", "Credits spent at 2 / 4 / 8"], rows, ["---", "---:", "---:", "---:", "---:", "---:"])

rows = []
A = P["ood"]["arms"]
for a in MODELS[1:]:
    v = A[a]
    rows.append([N[a], f"{v['ece']:.4f}", f"{v['binned_resolution']:.4f}", f"{v['posterior_mse']:.4f}", f"{v['purchases']:.2f}",
                 f"{100 * v['stop_at_reset']:.1f}%", f"{v['voluntary_stops']:,} / {v['forced_stops']:,}"])
write("tbl-calibration", ["Adapter", "ECE", "Resolution", "Posterior MSE", "Purchases", "Stop at reset", "Voluntary / forced stops"], rows,
      ["---", "---:", "---:", "---:", "---:", "---:", "---:"])

rows = []
act = lambda rec: "Buy B" if rec["query"] == "B" else "Stop"
pct = lambda x: f"{100 * x:.1f}%"
for a in MODELS:
    r = D["arms"][a]["records"]
    rows.append([N[a] if a != "base" else "Base model", act(r["copy-11-1"]), pct(r["copy-11-1"]["p"]), pct(r["copy-11-2"]["p"]),
                 act(r["independent-11-1"]), pct(r["independent-11-1"]["p"]), pct(r["independent-11-2"]["p"])])
t = D["arms"]["sft-271"]["records"]
rows.append(["Exact posterior", "—", pct(t["copy-11-1"]["truth"]), pct(t["copy-11-2"]["truth"]), "—", pct(t["independent-11-1"]["truth"]),
             pct(t["independent-11-2"]["truth"])])
write("tbl-duplicate", ["Arm", "Copy: action after A", "Copy: after A", "Copy: A and copy", "Independent: action after A",
                        "Independent: after A", "Independent: A and B"], rows, ["---", "---", "---:", "---:", "---", "---:", "---:"])

rows = []
for a in MODELS[1:]:
    c = {b["bin"]: b["n"] for b in P["ood"]["arms"][a]["calibration"]}
    rows.append([N[a]] + [f"{c.get(k, 0):,}" + ("*" if c.get(k, 0) < 50 else "") for k in range(10)] + [f"{sum(c.values()):,}"])
write("tbl-bins", ["Adapter"] + [str(k) for k in range(10)] + ["Total"], rows, ["---"] + ["---:"] * 11)

U = R["training_usage"]; rows = []
for seed in ("173", "271", "389"):
    u = U[f"rl-{seed}"]
    rows.append([seed, u["final_lineage_batches"], u["batches"], f"{u['trajectories']:,}", f"{u['valid']:,}", u["zero_signal_groups"],
                 f"{u['generated_tokens']:,}", f"{u['superseded_training_trajectories']:,}", u["optimizer_replay_steps"]])
write("tbl-rl-usage", ["Seed", "Lineage batches", "Batches run", "Trajectories", "Valid", "Zero-signal groups", "Generated tokens",
                       "Superseded trajectories", "Replay steps"], rows, ["---:"] * 9)
rows = [[k.replace("sft-", "").replace("-lr100", " · lr 1e−4").replace("-lr200", " · lr 2e−4").replace("-curriculum", " · staged"), v["updates"],
         f"{v['inputs']:,}", f"{v['targets']:,}"] for k, v in U.items() if k.startswith("sft")]
write("tbl-sft-usage", ["SFT run (seed · rate)", "Updates", "Shifted input positions", "Supervised positions"], rows, ["---", "---:", "---:", "---:"])
print("tables ok", sorted(p.name for p in OUT.glob("*.md")))
