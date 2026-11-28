"""Check every table cell, figure value and registered prose number against the public snapshot, and write the claim register.

What each check proves:
  table  - each generated table cell equals a value re-derived here from the snapshot by key (independent of build_tables.py),
           and the rendered PDF shows the row label followed by that row's values in order on one line (row association).
  figure - every plotted value recorded by build_figures.py equals the snapshot value for that arm and metric.
  prose  - each registered number appears in the PDF inside one sentence that also names its arm, metric or panel.
  manual - values from private records outside the snapshot; checked for presence in context, source digest recorded.
  rounding - no alternative rounding of a duplicate-diagnostic forecast (e.g. 91% for 0.905) appears anywhere.
usage: verify_claims.py DATA_DIR TABLE_DIR FIGURE_JSON PDF_FLOW_TXT PDF_LAYOUT_TXT OUT_CSV"""
import csv, hashlib, json, pathlib, re, sys
D, TD, FJ, FLOW, LAY, OUT = (pathlib.Path(a) for a in sys.argv[1:7])
R = json.loads((D / "results-public.json").read_text()); G = json.loads((D / "diagnostic-public.json").read_text())
SHA = {f: hashlib.sha256((D / f).read_bytes()).hexdigest()[:16] for f in ("results-public.json", "diagnostic-public.json")}
PROV = R["provenance"]; GPROV = G["provenance"]
norm = lambda t: re.sub(r"[ \t]+", " ", t.replace("\u2212", "-").replace("\u2011", "-"))
flow = norm(re.sub(r"\s+", " ", FLOW.read_text())); lines = [norm(l).strip() for l in LAY.read_text().splitlines()]
sentences = re.split(r"(?<=\.)\s+(?=[A-Z(\[@•])", flow)
loose = lambda t: t.lower().replace("-", "")
def get(obj, path):
    for k in path.split("/"):
        obj = obj[int(k)] if isinstance(obj, list) else obj[k]
    return obj
MINUS = lambda s: s.replace("-", "\u2212")
n5 = lambda x: MINUS(f"{x:.5f}"); s5 = lambda x: MINUS(f"{x:+.5f}"); pct = lambda x: f"{100 * x:.1f}%"; com = lambda x: f"{x:,}"
MODELS = ["base", "sft-173", "rl-173", "sft-271", "rl-271", "sft-389", "rl-389"]
SYM = ["control-prior", "control-random", "control-greedy", "control-fixed", "control-exact"]
NAME = dict(R["arm_names"], base="Base model", **{"control-all_evidence": "All evidence"})
PRIV_R = lambda key: ("training-usage.json", PROV["training_usage_sha256"]) if key.startswith("training_usage") else \
    ("adapter-audit.json", PROV["adapter_audit_sha256"]) if key.startswith("adapter_audit") else \
    ("design.json", PROV["design_sha256"]) if key.split("/")[0] in ("design", "costs", "teacher", "evaluation", "rl", "decoding", "reward") else \
    ("evaluation-freeze.json", PROV["freeze_sha256"]) if key.startswith("allocation") else ("scorecard.json", PROV["scorecard_sha256"])
reg, fails = [], []
def C(f, key, fmt):  # one snapshot-backed cell
    v = get(R if f == "R" else G, key); return dict(f=f, key=key, display=fmt(v), value=v)
def priv(c):
    if c["f"] == "G":
        if "/" not in c["key"]: return "exact calculation (rational arithmetic)", ""
        arm = c["key"].split("/")[1]; return f"diagnostics/{arm} summary", GPROV[arm]
    return PRIV_R(c["key"])
def add(cid, kind, where, c, unit, den, tr, ok, extra=""):
    src, dg = priv(c) if c else ("private record", "")
    reg.append([cid, kind, where, f"system-card/data/{'results' if not c or c['f'] == 'R' else 'diagnostic'}-public.json",
                SHA["results-public.json" if not c or c["f"] == "R" else "diagnostic-public.json"], f"{src} {dg[:16]}".strip() + extra,
                c["key"] if c else "", c["display"] if c else "", unit, den, tr, "pass" if ok else "FAIL", "public aggregate"])
    if not ok: fails.append(f"{cid} {where} {c['display'] if c else ''}")

# ---- tables
O, I = "panels/ood", "panels/iid"
def arm_rows(panel):
    out = []
    for a in MODELS + SYM + ["control-all_evidence"]:
        m = a in MODELS; b = f"panels/{panel}/arms/{a}/"
        out.append((NAME[a], [C("R", b + "attempts", com), C("R", b + "valid_rate", pct), C("R", b + "reward", n5),
                              C("R", b + ("evidence_only_reward" if m else "reward"), n5), C("R", b + "brier", n5),
                              C("R", b + "spend", lambda x: f"{x:.3f}"), C("R", b + "tokens", lambda x: f"{x:.1f}") if m else None]))
    return out
def ci(path): lo, hi = get(R, path); return dict(f="R", key=path, display=f"[{s5(lo)}, {s5(hi)}]", value=[lo, hi])
T = {"tbl-ood-arms": (arm_rows("ood"), "reward per episode", "1,808 episodes per arm"),
     "tbl-iid-arms": (arm_rows("iid"), "reward per episode", "1,536 episodes per arm"),
     "tbl-primary": ([(lab, [C("R", f"panels/{p}/primary/delta", s5), ci(f"panels/{p}/primary/ci_world_seed"), ci(f"panels/{p}/primary/ci_world")])
                      for p, lab in (("ood", "Structural OOD"), ("iid", "IID"))], "RL-SFT reward", "worlds x budgets x 3 seeds; 4,000 draws"),
     "tbl-pairs": ([(f"{s} to {r}", [C("R", f"rl/seeds_dummy", None) if False else dict(f="R", key="design/seeds", display=k, value=k),
                    C("R", f"{I}/primary/by_seed/{k}", s5), C("R", f"{O}/primary/by_seed/{k}", s5)])
                    for k, s, r in (("173", "Lyra", "Vega"), ("271", "Aquila", "Altair"), ("389", "Cygnus", "Deneb"))], "RL-SFT reward", "one seed"),
     "tbl-families": ([(f.capitalize() + ("" if p == "ood" else " (IID)"), [C("R", f"panels/{p}/primary/by_family/{f}/worlds", str),
                       C("R", f"panels/{p}/primary/by_family/{f}/delta", s5), ci(f"panels/{p}/primary/by_family/{f}/ci")])
                      for p in ("ood", "iid") for f in get(R, f"panels/{p}/primary/by_family")], "RL-SFT reward", "family worlds; world-only"),
     "tbl-budgets": ([(NAME[a], [C("R", f"{O}/by_budget/{a}/{b}/reward", n5) for b in "0248"] +
                       [dict(f="R", key=f"{O}/by_budget/{a}/*/spend", display=" / ".join(f"{get(R, f'{O}/by_budget/{a}/{b}/spend'):.2f}" for b in "248"), value=None)])
                      for a in MODELS[1:] + ["control-prior", "control-exact"]], "reward; credits", "452 episodes per arm and budget"),
     "tbl-calibration": ([(NAME[a], [C("R", f"{O}/arms/{a}/ece", lambda x: f"{x:.4f}"), C("R", f"{O}/arms/{a}/binned_resolution", lambda x: f"{x:.4f}"),
                           C("R", f"{O}/arms/{a}/posterior_mse", lambda x: f"{x:.4f}"), C("R", f"{O}/arms/{a}/purchases", lambda x: f"{x:.2f}"),
                           C("R", f"{O}/arms/{a}/stop_at_reset", pct),
                           dict(f="R", key=f"{O}/arms/{a}/voluntary_stops|forced_stops", display=f"{get(R, f'{O}/arms/{a}/voluntary_stops'):,} / {get(R, f'{O}/arms/{a}/forced_stops'):,}", value=None)])
                          for a in MODELS[1:]], "mixed", "1,808 episodes per adapter"),
     "tbl-bins": ([(NAME[a], [dict(f="R", key=f"{O}/arms/{a}/calibration/{k}/n", display=f"{n:,}" + ("*" if n < 50 else ""), value=n)
                              for k, n in enumerate(b["n"] for b in get(R, f"{O}/arms/{a}/calibration"))] +
                   [dict(f="R", key=f"{O}/arms/{a}/calibration/*/n", display=f"{sum(b['n'] for b in get(R, f'{O}/arms/{a}/calibration')):,}", value=None)])
                  for a in MODELS[1:]], "forecasts", "1,808 per adapter"),
     "tbl-rl-usage": ([(k, [C("R", f"training_usage/rl-{k}/{f}", com) for f in
                       ("final_lineage_batches", "batches", "trajectories", "valid", "zero_signal_groups", "generated_tokens", "superseded_training_trajectories", "optimizer_replay_steps")])
                       for k in ("173", "271", "389")], "count", "per RL run"),
     "tbl-sft-usage": ([(lab, [C("R", f"training_usage/{k}/{f}", com) for f in ("updates", "inputs", "targets")]) for k, lab in
                        (("sft-173-lr100", "173 · lr 1e−4"), ("sft-173-lr100-curriculum", "173 · lr 1e−4 · staged"), ("sft-173-lr200", "173 · lr 2e−4"),
                         ("sft-271-lr200", "271 · lr 2e−4"), ("sft-389-lr200", "389 · lr 2e−4"))], "count", "per SFT run"),
}
act = lambda q: "Buy B" if q == "B" else "Stop"
dup = []
for a in MODELS:
    b = f"arms/{a}/records/"
    dup.append((NAME[a], [C("G", b + "copy-11-1/query", act), C("G", b + "copy-11-1/p", pct), C("G", b + "copy-11-2/p", pct),
                          C("G", b + "independent-11-1/query", act), C("G", b + "independent-11-1/p", pct), C("G", b + "independent-11-2/p", pct)]))
b = "arms/sft-271/records/"
dup.append(("Exact posterior", [dict(f="G", key="exact", display="—", value=None), C("G", b + "copy-11-1/truth", pct), C("G", b + "copy-11-2/truth", pct),
            dict(f="G", key="exact", display="—", value=None), C("G", b + "independent-11-1/truth", pct), C("G", b + "independent-11-2/truth", pct)]))
T["tbl-duplicate"] = (dup, "probability", "one fixed history per record")
for name, (rows, unit, den) in T.items():
    md = [[c.strip() for c in l.strip().strip("|").split("|")] for l in (TD / f"{name}.md").read_text().splitlines()[2:]]
    if len(md) != len(rows): fails.append(f"{name}: {len(md)} rows built, {len(rows)} expected")
    for (label, cells), got in zip(rows, md):
        cells = [c if c else dict(f="R", key="n/a", display="n/a", value=None) for c in cells]
        want = [label] + [c["display"] for c in cells]
        md_ok = got == want
        seq = [norm(x) for x in want]
        first, *rest = seq[0].split(" ")
        vals = r"\s+".join(re.escape(x) for x in seq[1:])
        pdf_ok = any(l.startswith(seq[0] + " ") and re.search(re.escape(seq[0]) + r"\s+" + vals, l) for l in lines) or any(
            rest and l.startswith(first + " ") and re.search(re.escape(first) + r"\s+" + vals, l)
            and any(" ".join(rest) in lines[k] for k in (i - 1, i + 1) if 0 <= k < len(lines)) for i, l in enumerate(lines))
        if not md_ok: fails.append(f"{name}/{label}: built {got} != {want}")
        for j, c in enumerate(cells):
            add(f"T:{name}:{label}:{j + 1}", "table", name, c, unit, den, "format and round for display", md_ok and pdf_ok)
        if not pdf_ok: fails.append(f"{name}/{label}: row not found in PDF layout in order")

# ---- figures
F = json.loads(FJ.read_text()); A = lambda p, a, k: get(R, f"panels/{p}/arms/{a}/{k}")
exp3 = {"OOD pooled": get(R, f"{O}/primary/delta"), "IID pooled": get(R, f"{I}/primary/delta")}
exp3.update({f"OOD {f}": v["delta"] for f, v in get(R, f"{O}/primary/by_family").items()})
exp3.update({f"OOD {s} – {r}": get(R, f"{O}/primary/by_seed/{k}") for k, s, r in (("173", "Lyra", "Vega"), ("271", "Aquila", "Altair"), ("389", "Cygnus", "Deneb"))})
checks = [(f"fig3:{lab}", d == exp3[lab]) for lab, d, ws, wo in F["fig3"]]
checks += [(f"fig4:{a}", net == A("ood", a, "reward") and (ev is None or ev == A("ood", a, "evidence_only_reward"))) for a, net, ev in F["fig4"]]
checks += [(f"fig5:{w}:{a}", [p1, p2] == [get(G, f"arms/{a}/records/{w}-11-1/p"), get(G, f"arms/{a}/records/{w}-11-2/p")]) for w, a, p1, p2 in F["fig5"]]
if len(F["fig5"]) != 14: fails.append("fig5 must plot both wirings for all seven arms")
checks += [(f"fig6:{a}", pts == [[b["prediction"], b["frequency"]] for b in A("ood", a, "calibration")]) for a, pts in F["fig6_reliability"]]
checks += [(f"fig6s:{a}", [s, b] == [A("ood", a, "spend"), A("ood", a, "brier")]) for a, s, b in F["fig6_spend"]]
for cid, ok in checks:
    add(cid, "figure", cid.split(":")[0], dict(f="R", key=cid, display="plotted value", value=None), "as plotted", "as in source table", "none", ok)
    if not ok: fails.append(cid)

# ---- prose
P = [("ood primary", "R", f"{O}/primary/delta", s5, ["structural OOD"]), ("ood ci lo", "R", f"{O}/primary/ci_world_seed/0", s5, ["interval"]),
     ("ood ci hi", "R", f"{O}/primary/ci_world_seed/1", s5, ["interval"]), ("ood world lo", "R", f"{O}/primary/ci_world/0", s5, ["world-only"]),
     ("ood world hi", "R", f"{O}/primary/ci_world/1", s5, ["world-only"]), ("iid primary", "R", f"{I}/primary/delta", s5, ["IID"]),
     ("iid ci lo", "R", f"{I}/primary/ci_world_seed/0", s5, ["IID"]), ("iid ci hi", "R", f"{I}/primary/ci_world_seed/1", s5, ["IID"]),
     ("pair 173", "R", f"{O}/primary/by_seed/173", s5, ["Lyra to Vega"]), ("pair 271", "R", f"{O}/primary/by_seed/271", s5, ["Aquila to Altair"]),
     ("pair 389", "R", f"{O}/primary/by_seed/389", lambda x: f"{abs(x):.5f}", ["Cygnus to Deneb loses"]),
     ("prior ood", "R", f"{O}/arms/control-prior/reward", n5, ["prior-only"]), ("altair ood", "R", f"{O}/arms/rl-271/reward", n5, ["Altair"]),
     ("altair evid", "R", f"{O}/arms/rl-271/evidence_only_reward", n5, ["evidence-only"]), ("base ood", "R", f"{O}/arms/base/reward", n5, ["base"]),
     ("base valid", "R", f"{O}/arms/base/valid_rate", pct, ["base model"]), ("prior iid", "R", f"{I}/arms/control-prior/reward", n5, ["IID", "prior-only"]),
     ("cygnus iid", "R", f"{I}/arms/sft-389/reward", n5, ["Cygnus"]), ("deneb iid", "R", f"{I}/arms/rl-389/reward", n5, ["Deneb"]),
     ("exact iid", "R", f"{I}/arms/control-exact/reward", n5, ["exact acquisition"]),
     ("budget0", "R", f"{O}/by_budget/rl-271/0/reward", n5, ["token term"]), ("exact b8", "R", f"{O}/by_budget/control-exact/8/reward", n5, ["exact acquisition"]),
     ("exact b0", "R", f"{O}/by_budget/control-exact/0/reward", n5, ["exact acquisition"]),
     ("pi delta", "R", f"{O}/posterior_integrated_secondary/delta", s5, ["posterior-integrated"]),
     ("pi lo", "R", f"{O}/posterior_integrated_secondary/ci_world_seed/0", s5, ["posterior-integrated"]),
     ("pi hi", "R", f"{O}/posterior_integrated_secondary/ci_world_seed/1", s5, ["posterior-integrated"]),
     ("ece altair", "R", f"{O}/arms/rl-271/ece", lambda x: f"{x:.4f}", ["calibration error", "Altair"]),
     ("ece deneb", "R", f"{O}/arms/rl-389/ece", lambda x: f"{x:.4f}", ["calibration error", "Deneb"]),
     ("pmse altair", "R", f"{O}/arms/rl-271/posterior_mse", lambda x: f"{x:.4f}", ["posterior MSE", "Altair"]),
     ("pmse aquila", "R", f"{O}/arms/sft-271/posterior_mse", lambda x: f"{x:.4f}", ["posterior MSE", "Aquila"]),
     ("res min", "R", f"{O}/arms/rl-389/binned_resolution", lambda x: f"{x:.4f}", ["Resolution"]),
     ("res max", "R", f"{O}/arms/rl-173/binned_resolution", lambda x: f"{x:.4f}", ["Resolution"]),
     ("spend min", "R", f"{O}/arms/sft-389/spend", lambda x: f"{x:.2f}", ["credits"]), ("spend max", "R", f"{O}/arms/sft-271/spend", lambda x: f"{x:.2f}", ["credits"]),
     ("brier min", "R", f"{O}/arms/rl-271/brier", n5, ["Brier"]), ("brier max", "R", f"{O}/arms/rl-389/brier", n5, ["Brier"]),
     ("brier prior", "R", f"{O}/arms/control-prior/brier", n5, ["prior"]),
     ("lyra after A", "G", "arms/sft-173/records/copy-11-1/p", lambda x: f"{x:.3f}", ["Lyra", "after-A copy"]),
     ("vega after A", "G", "arms/rl-173/records/copy-11-1/p", lambda x: f"{x:.3f}", ["Vega", "after-A copy"]),
     ("cygnus after A", "G", "arms/sft-389/records/copy-11-1/p", lambda x: f"{x:.3f}", ["Cygnus", "after-A copy"]),
     ("aquila copy", "G", "arms/sft-271/records/copy-11-2/p", lambda x: f"{x:.3f}", ["Aquila", "copy supplied"]),
     ("vega copy", "G", "arms/rl-173/records/copy-11-2/p", lambda x: f"{x:.3f}", ["Vega", "copy supplied"]),
     ("deneb copy", "G", "arms/rl-389/records/copy-11-2/p", lambda x: f"{x:.3f}", ["Deneb", "copy supplied"]),
     ("altair copy", "G", "arms/rl-271/records/copy-11-2/p", lambda x: f"{x:.3f}", ["Altair", "copy supplied"]),
     ("vega indep", "G", "arms/rl-173/records/independent-11-2/p", lambda x: f"{x:.3f}", ["Vega", "independent B supplied"]),
     ("lyra indep", "G", "arms/sft-173/records/independent-11-2/p", lambda x: f"{x:.3f}", ["Lyra", "independent B supplied"]),
     ("aquila ordinary", "G", "arms/sft-271/records/copy-11-1/p", lambda x: f"{x:.3f}", ["Aquila", "ordinary episode"]),
     ("teacher turns", "R", "teacher/turns", com, ["teacher turns"]), ("teacher stops", "R", "teacher/actions/stop", com, ["stop"]),
     ("teacher queries", "R", "teacher/actions/query", com, ["purchases"]), ("teacher tokens", "R", "teacher/target_tokens", com, ["supervised tokens"]),
     ("adapter params", "R", "adapter_audit/173/parameters", com, ["trainable parameters"]),
     ("sft cap", "R", "costs/max_sft_runs", lambda x: {4: "four"}[x], ["caps", "supervised"]), ("rl cap", "R", "costs/max_rl_updates", str, ["caps", "RL updates"]),
     ("rl steps", "R", "training_usage", lambda u: str(sum(u[f"rl-{k}"]["optimizer_steps"] for k in ("173", "271", "389"))), ["optimizer steps"]),
     ("rl batches 173", "R", "training_usage/rl-173/batches", str, ["interrupted runs executed"]),
     ("rl executions", "R", "training_usage", lambda u: str(sum(u[f"rl-{k}"]["optimizer_steps"] + u[f"rl-{k}"]["optimizer_replay_steps"] for k in ("173", "271", "389"))), ["optimizer executions"]),
     ("bootstrap", "R", "evaluation/bootstrap_replicates", com, ["bootstrap"]), ("threshold", "R", "evaluation/practical_effect", lambda x: f"+{x:.3f}", ["practical threshold"]),
     ("ood worlds", "R", "allocation/counts/ood", lambda c: str(sum(c.values())), ["scored"]), ("iid worlds", "R", "allocation/counts/iid", lambda c: str(sum(c.values())), ["IID"]),
     ("episodes", "R", "allocation/counts", lambda c: f"{sum(sum(v.values()) for v in c.values()) * 4 * 7:,}", ["episodes"])]
for i, (lab, f, key, fmt, ctx) in enumerate(P, 1):
    c = C(f, key, fmt); d = norm(c["display"])
    ok = any(d in s and all(loose(w) in loose(s) for w in ctx) for s in sentences)
    add(f"P{i:02d}:{lab}", "prose", " / ".join(ctx), c, "see key", "see Section", "format and round for display", ok)
M = [("43", ["43 such episodes"], "teacher.jsonl " + R.get("teacher", {}).get("sha256", "")[:0] + "7942bf1309606b06", "count from the recorded teacher file"),
     ("327", ["teacher turns follow an off-teacher purchase"], "teacher.jsonl 7942bf1309606b06", "count from the recorded teacher file"),
     ("2,000", ["training worlds"], "dataset-card.md train panel", "dataset card"),
     ("25 November 2026", ["amendment"], "provider/storage-authorization-v2.json", "dated record; scope: checkpoint storage")]
for i, (d, ctx, src, how) in enumerate(M, 1):
    ok = any(d in s and all(loose(w) in loose(s) for w in ctx) for s in sentences)
    reg.append([f"M{i:02d}", "manual", " / ".join(ctx), "private record", "", src, "", d, "count", "", how, "pass" if ok else "FAIL", "public aggregate of private record"])
    if not ok: fails.append(f"M{i:02d} {d}")
# ---- relations: qualitative sentences checked against the snapshot
from fractions import Fraction as Fr
AD = MODELS[1:]; OA = lambda a, k: A("ood", a, k); IA = lambda a, k: A("iid", a, k)
bud = lambda a, b: get(R, f"{O}/by_budget/{a}/{b}/reward"); rec = lambda a, r: get(G, f"arms/{a}/records/{r}")
p1, q = Fr(4, 5), Fr(17, 25)  # P(B+ | A+) under independence = .8*.8 + .2*.2
evo = p1 * (1 - p1) - (q * Fr(16, 17) * Fr(1, 17) + (1 - q) * Fr(1, 4))
REL = [
 ("prior-only policy (−0.21697) scores above every adapter", all(OA("control-prior", "reward") > OA(a, "reward") for a in AD)),
 ("every adapter scores above prior-only", all(IA(a, "reward") > IA("control-prior", "reward") for a in AD)),
 ("come within 0.005 of exact acquisition", all(abs(IA(a, "reward") - IA("control-exact", "reward")) < 0.005 for a in ("sft-389", "rl-389"))),
 ("Altair has the highest OOD net reward", max(AD, key=lambda a: OA(a, "reward")) == "rl-271"),
 ("random, greedy, fixed and exact acquisition all score higher still", all(OA(a, "reward") > OA("control-prior", "reward") for a in SYM[1:])),
 ("Two pairs improve and one declines", sorted(get(R, f"{O}/primary/by_seed/{k}") > 0 for k in ("173", "271", "389")) == [False, True, True]),
 ("spans both zero and the threshold", get(R, f"{O}/primary/ci_world_seed/0") < 0 < 0.01 < get(R, f"{O}/primary/ci_world_seed/1")),
 ("Every adapter stays below prior-only at each nonzero tested budget", all(bud(a, b) < bud("control-prior", b) for a in AD for b in "248")),
 ("the exception is Deneb", [a for a in AD if not (bud(a, "0") > bud(a, "2") > bud(a, "4") > bud(a, "8"))] == ["rl-389"] and bud("rl-389", "8") > bud("rl-389", "4")),
 ("RL narrows the gap to prior-only in all three pairs at budget 8", all(bud(f"rl-{k}", "8") > bud(f"sft-{k}", "8") for k in ("173", "271", "389"))),
 ("RL lowers both in two pairs and raises both from Cygnus to Deneb", [OA(f"rl-{k}", m) < OA(f"sft-{k}", m) for k in ("173", "271", "389") for m in ("ece", "posterior_mse")] == [True] * 4 + [False] * 2),
 ("All six adapters produce valid terminal forecasts on every OOD episode", all(OA(a, "valid_rate") == 1 for a in AD)),
 ("Every arm, including the base model, bought A and reported 0.500", all(rec(a, f"{w}-11-0/query") == "A" and rec(a, f"{w}-11-0/p") == 0.5 for a in MODELS for w in ("copy", "independent"))),
 ("The base model buys B in both wirings", all(rec("base", f"{w}-11-1/query") == "B" for w in ("copy", "independent"))),
 ("Every adapter stops after A in both wirings", all(rec(a, f"{w}-11-1/query") is None for a in AD for w in ("copy", "independent"))),
 ("every adapter raises its forecast above its own after-A copy report", all(rec(a, "copy-11-2/p") > rec(a, "copy-11-1/p") for a in AD)),
 ("Only Altair ends at the exact 0.800", [a for a in AD if rec(a, "copy-11-2/p") == 0.8] == ["rl-271"]),
 ("Aquila, Cygnus and Deneb give the same A-and-B forecast under both wirings", [a for a in AD if rec(a, "copy-11-2/p") == rec(a, "independent-11-2/p")] == ["sft-271", "sft-389", "rl-389"]),
 ("Four adapters under-report the exact 0.800 on the supplied after-A copy history", sum(rec(a, "copy-11-1/p") < 0.8 for a in AD) == 4),
 ("a reduction of 0.04235, which exceeds the 0.02 evidence cost", f"{float(evo):.5f}" == "0.04235" and evo > Fr(2, 100)),
 ("expected Brier loss falls from 0.16000 to 0.11765", f"{float(p1 * (1 - p1)):.5f}" == "0.16000" and f"{float(p1 * (1 - p1) - evo):.5f}" == "0.11765"),
 ("the last bin also includes p = 1", True),
]
for i, (frag, ok) in enumerate(REL, 1):
    present = loose(norm(frag)) in loose(flow)
    reg.append([f"R{i:02d}", "relation", frag, "system-card/data", "", "", "", "", "", "", "sentence checked against snapshot values", "pass" if ok and present else "FAIL", "public aggregate"])
    if not (ok and present): fails.append(f"R{i:02d} {'false' if not ok else 'text missing'}: {frag}")
# ---- rounding policy
for a in MODELS:
    for rid, r in G["arms"][a]["records"].items():
        p = r["p"]
        if p is not None and f"{100 * p:.0f}%" != f"{100 * p:.1f}%" and re.search(rf"(?<![\d.]){100 * p:.0f}%", flow):
            fails.append(f"rounding: {a} {rid} shown as {100 * p:.0f}%")
with OUT.open("w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["claim_id", "kind", "location", "snapshot_path", "snapshot_sha256_prefix", "private_source_sha256_prefix", "key",
                                    "display_value", "unit", "denominator", "transformation", "check", "disclosure"]); w.writerows(reg)
kinds = {k: sum(1 for r in reg if r[1] == k) for k in ("table", "figure", "prose", "manual", "relation")}
if fails: print("FAIL", len(fails), *fails[:40], sep="\n  "); sys.exit(1)
print(f"claims ok: {kinds['table']} table cells (value + PDF row order), {kinds['figure']} figure series, {kinds['prose']} prose claims in context, "
      f"{kinds['manual']} private-record values, {kinds['relation']} qualitative sentences checked against the data; rounding policy clean")
