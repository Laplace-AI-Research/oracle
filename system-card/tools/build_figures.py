"""Draw the six System Card figures from the public-safe snapshot. usage: build_figures.py DATA_DIR OUT_DIR"""
import json, pathlib, sys
from fractions import Fraction
import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
for f in (ROOT / "assets/fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))
NAVY, INK, MUTED, RULE, FILL, PALE = "#02338A", "#23262D", "#6B7079", "#D6D7D3", "#F5F5F3", "#AFC0E0"
plt.rcParams.update({"font.family": "Inter", "font.size": 8.6, "text.color": INK, "axes.edgecolor": RULE,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "svg.fonttype": "path", "svg.hashsalt": "oracle-system-card", "figure.dpi": 100})
R = json.loads((DATA / "results-public.json").read_text())
D = json.loads((DATA / "diagnostic-public.json").read_text())
OOD, IID = R["panels"]["ood"], R["panels"]["iid"]
PAIRS = [("173", "Lyra", "Vega"), ("271", "Aquila", "Altair"), ("389", "Cygnus", "Deneb")]
MODELS = ["base", "sft-173", "rl-173", "sft-271", "rl-271", "sft-389", "rl-389"]
NAME = R["arm_names"]
FIG = {}

def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None, "Creator": "Laplace Research"})
    plt.close(fig)

def box(ax, x, y, w, h, title, body="", fc="white", ec=INK, tc=INK, lw=0.8, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc=fc, ec=ec, lw=lw,
                                ls=(0, (3, 2)) if dashed else "-"))
    ax.text(x + 0.012, y + h - 0.03, title, ha="left", va="top", fontsize=8.8, weight=600, color=tc)
    if body:
        ax.text(x + 0.012, y + h - 0.085, body, ha="left", va="top", fontsize=8.0, color=MUTED if tc == INK else tc, linespacing=1.35)

def arrow(ax, a, b, color=INK, text=None, off=(0, 0.02), ls="-"):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=0.8, color=color, mutation_scale=7, ls=ls, shrinkA=0, shrinkB=0))
    if text:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, ha="center", va="bottom", fontsize=8.0, color=MUTED)

def legend(fig, x, y, items):
    hs = [Line2D([], [], ls="none", marker=m, ms=4.2, color=c, mfc=fc, mec=c, label=l) for m, c, fc, l in items]
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(x, y), ncol=len(hs), frameon=False, fontsize=8.0,
               handletextpad=0.3, columnspacing=1.2, borderaxespad=0, labelcolor=MUTED)

def blank(w, h):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    return fig, ax

# 1 system boundary
fig, ax = blank(6.5, 3.0)
ax.add_patch(FancyBboxPatch((0.005, 0.03), 0.6, 0.86, boxstyle="round,pad=0,rounding_size=0.015", fc=FILL, ec="none"))
ax.text(0.02, 0.86, "SIMULATOR SIDE  ·  hidden from the policy", fontsize=8.0, color=MUTED, weight=600, va="top")
ax.add_patch(FancyBboxPatch((0.64, 0.03), 0.355, 0.86, boxstyle="round,pad=0,rounding_size=0.015", fc="white", ec=NAVY, lw=0.9))
ax.text(0.655, 0.86, "POLICY SIDE  ·  public observation only", fontsize=8.0, color=NAVY, weight=600, va="top")
box(ax, 0.02, 0.52, 0.18, 0.27, "World generator", "law, hidden state,\nnoise, sensor menu")
box(ax, 0.23, 0.52, 0.17, 0.27, "Simulator", "budget ledger,\nlegal-action check,\nreadings on purchase")
box(ax, 0.43, 0.52, 0.16, 0.27, "Public view", "law text, prices,\nbudget, history")
box(ax, 0.02, 0.07, 0.27, 0.3, "Scorer", "Brier on final forecast,\ncredits, output tokens;\ninvalid output kept")
box(ax, 0.32, 0.07, 0.27, 0.3, "Exact posterior (reference)", "Bayes update over the\nstated law; scoring and\ndiagnostics only")
box(ax, 0.67, 0.52, 0.31, 0.27, "Inkling 2 Mini + Oracle adapter", "reads the public view;\nreturns a forecast and\nBUY source or STOP", ec=NAVY, tc=NAVY)
box(ax, 0.67, 0.07, 0.31, 0.3, "Strict parser", "one action per turn;\nmalformed or illegal\noutput ends the episode", ec=NAVY, tc=NAVY)
arrow(ax, (0.20, 0.655), (0.23, 0.655)); arrow(ax, (0.40, 0.655), (0.43, 0.655))
arrow(ax, (0.59, 0.655), (0.67, 0.655), color=NAVY)
arrow(ax, (0.825, 0.52), (0.825, 0.37), color=NAVY)
ax.plot([0.67, 0.64, 0.64, 0.315], [0.22, 0.22, 0.445, 0.445], color=INK, lw=0.8)
arrow(ax, (0.315, 0.445), (0.315, 0.52))
ax.text(0.33, 0.455, "validated action", fontsize=8.0, color=MUTED, ha="left", va="bottom")
arrow(ax, (0.11, 0.52), (0.11, 0.37), ls=(0, (2, 2))); arrow(ax, (0.455, 0.52), (0.455, 0.37), ls=(0, (2, 2)))
ax.plot([0.622, 0.622], [0.05, 0.87], color=NAVY, lw=1.2, ls=(0, (4, 2)))
save(fig, "fig1-system-boundary")

# 2 lineage
fig, ax = blank(6.5, 2.35)
box(ax, 0.01, 0.36, 0.2, 0.28, "Inkling 2 Mini", "shared base, frozen;\nalso evaluated as\nthe base arm")
for i, (seed, s, r) in enumerate(PAIRS):
    y = 0.70 - i * 0.31
    box(ax, 0.33, y, 0.22, 0.22, s, f"SFT · seed {seed}", ec=INK)
    box(ax, 0.72, y, 0.22, 0.22, r, f"RL from {s} · seed {seed}", ec=NAVY, tc=NAVY)
    arrow(ax, (0.21, 0.5), (0.33, y + 0.11))
    arrow(ax, (0.55, y + 0.11), (0.72, y + 0.11), color=NAVY, text="32 RL updates", off=(0, 0.012))
ax.text(0.33, 0.995, "rank-16 LoRA · attention + unembedding · MLP frozen", fontsize=8.0, color=MUTED, ha="left", va="top")
save(fig, "fig2-lineage")

# 3 paired effects
P, Q = OOD["primary"], IID["primary"]
rows = [("OOD pooled", P["delta"], P["ci_world_seed"], P["ci_world"], True), ("IID pooled", Q["delta"], Q["ci_world_seed"], Q["ci_world"], True)]
rows += [(f"OOD {f}", v["delta"], None, v["ci"], False) for f, v in P["by_family"].items()]
rows += [(f"OOD {s} – {r}", P["by_seed"][k], None, None, False) for k, s, r in PAIRS]
fig, ax = plt.subplots(figsize=(6.5, 3.0)); fig.subplots_adjust(left=0.2, right=0.97, top=0.84, bottom=0.17)
for i, (lab, d, ws, wo, lead) in enumerate(rows):
    y = len(rows) - 1 - i
    if ws: ax.plot(ws, [y, y], color=NAVY, lw=1.0, solid_capstyle="butt")
    if wo: ax.plot(wo, [y, y], color=NAVY if not ws else PALE, lw=4.0 if ws else 1.0, solid_capstyle="butt", zorder=2)
    ax.plot([d], [y], "o", ms=4.5 if lead else 3.8, color=NAVY if lead or wo else "white", mec=NAVY, mew=1.0, zorder=3)
    FIG.setdefault("fig3", []).append([lab, d, ws, wo])
    ax.text(0.046, y, f"{d:+.4f}", va="center", fontsize=8.0, color=INK, family="Geist Mono")
ax.axvline(0, color=INK, lw=0.7); ax.axvline(0.01, color=MUTED, lw=0.7, ls=(0, (3, 2)))
ax.text(0.0103, -0.5, "threshold +0.010", fontsize=8.0, color=MUTED, va="bottom")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8.4, color=INK)
ax.set_xlim(-0.02, 0.055); ax.set_ylim(-0.6, len(rows) - 0.2); ax.set_xlabel("RL minus SFT mean net reward per episode (positive favours RL)")
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
fig.text(0.2, 0.975, "Pooled rows: thin line, 95% world-and-seed interval; thick pale bar, world-only interval.\n"
         "Family rows: world-only intervals. Pair rows: one training seed each, no interval.", fontsize=8.0, color=MUTED, va="top", linespacing=1.4)
save(fig, "fig3-paired-effects")

# 4 baselines and accounting
A = OOD["arms"]
order = ["control-exact", "control-fixed", "control-greedy", "control-random", "control-prior", "rl-271", "rl-173", "sft-173", "sft-389", "sft-271", "rl-389"]
fig, ax = plt.subplots(figsize=(6.5, 3.3)); fig.subplots_adjust(left=0.24, right=0.97, top=0.88, bottom=0.14)
for i, a in enumerate(order):
    y = len(order) - i; sym = a.startswith("control")
    FIG.setdefault("fig4", []).append([a, A[a]["reward"], None if sym else A[a]["evidence_only_reward"]])
    net = A[a]["reward"]; ax.plot([net, 0], [y, y], color=RULE, lw=0.6, zorder=1)
    ax.plot([net], [y], "s" if sym else "o", ms=4.4, color=MUTED if sym else NAVY, zorder=3)
    if not sym:
        ev = A[a]["evidence_only_reward"]; ax.plot([ev], [y], "o", ms=4.4, mfc="white", mec=NAVY, mew=1.0, zorder=3)
    ax.text(-0.115, y, f"{net:.4f}", va="center", fontsize=8.0, family="Geist Mono", color=INK)
ax.axvline(A["control-prior"]["reward"], color=MUTED, lw=0.6, ls=(0, (2, 2)))
ax.set_yticks(range(1, len(order) + 1)); ax.set_yticklabels([NAME[a] for a in order][::-1], fontsize=8.4, color=INK)
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_xlim(-0.30, -0.10); ax.set_xlabel("Structural-OOD mean reward per episode, all budgets (higher is better)")
legend(fig, 0.235, 0.985, [("s", MUTED, MUTED, "symbolic (no token term)"), ("o", NAVY, NAVY, "adapter, net"),
                             ("o", NAVY, "white", "adapter, evidence-only")])
fig.text(0.24, 0.925, f"Not ranked: base {A['base']['reward']:.4f} (47.5% invalid); all-evidence {A['control-all_evidence']['reward']:.4f} (privileged).",
         fontsize=8.0, color=MUTED, va="top")
save(fig, "fig4-baselines")

# 5 duplicate diagnostic: one panel per wiring, recorded forecasts on supplied histories
fig = plt.figure(figsize=(6.5, 3.4))
ax0 = fig.add_axes([0.0, 0.12, 0.25, 0.84]); ax0.set_xlim(0, 1); ax0.set_ylim(0, 1); ax0.axis("off")
for y0, title, copy in ((0.53, "Copy wiring", True), (0.04, "Independent wiring", False)):
    ax0.text(0.02, y0 + 0.42, title.replace(" wiring", ": sketch"), fontsize=8.4, weight=600, va="top")
    ax0.add_patch(FancyBboxPatch((0.02, y0 + 0.1), 0.3, 0.16, boxstyle="round,pad=0,rounding_size=0.02", fc=FILL, ec=INK, lw=0.7))
    ax0.text(0.17, y0 + 0.18, "signal", ha="center", va="center", fontsize=8.0)
    if copy:
        ax0.add_patch(FancyBboxPatch((0.42, y0 + 0.1), 0.3, 0.16, boxstyle="round,pad=0,rounding_size=0.02", fc="white", ec=INK, lw=0.7))
        ax0.text(0.57, y0 + 0.18, "sensor", ha="center", va="center", fontsize=8.0); arrow(ax0, (0.32, y0 + 0.18), (0.42, y0 + 0.18))
        for yy, lab in ((y0 + 0.33, "A"), (y0 + 0.03, "B = A")):
            arrow(ax0, (0.72, y0 + 0.18), (0.8, yy)); ax0.text(0.82, yy, lab, va="center", fontsize=8.0, color=NAVY)
    else:
        for yy, lab in ((y0 + 0.33, "A (80%)"), (y0 + 0.03, "B (80%)")):
            arrow(ax0, (0.32, y0 + 0.18), (0.55, yy)); ax0.text(0.57, yy, lab, va="center", fontsize=8.0, color=NAVY)
exact_a, exact_ind = float(Fraction(4, 5)), float(Fraction(16, 17))
panels = [("Copy wiring", "copy", [(exact_a, "-", "exact 0.800")]),
          ("Independent wiring", "independent", [(exact_a, "-", "after A 0.800"), (exact_ind, (0, (3, 2)), "after A, B 0.941")])]
for k, (title, wid, lines) in enumerate(panels):
    ax = fig.add_axes([0.36 + 0.32 * k, 0.27, 0.28, 0.58])
    for i, a in enumerate(MODELS):
        r = D["arms"][a]["records"]; y = len(MODELS) - 1 - i
        p1, p2 = r[f"{wid}-11-1"]["p"], r[f"{wid}-11-2"]["p"]
        FIG.setdefault("fig5", []).append([wid, a, p1, p2])
        ax.plot([p1, p2], [y, y], color=PALE, lw=1.6, zorder=1)
        ax.plot([p1], [y], "o", ms=4.8, mfc="white", mec=NAVY, mew=1.0, zorder=3)
        ax.plot([p2], [y], "o", ms=4.8, color=NAVY, zorder=3)
    for x, ls, lab in lines:
        ax.axvline(x, color=INK if ls == "-" else MUTED, lw=0.8, ls=ls)
    ax.set_title(title, fontsize=8.4, loc="left", color=INK, weight=600)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([NAME[a] if a != "base" else "Base" for a in MODELS][::-1] if k == 0 else [], fontsize=8.4, color=INK)
    ax.set_xlim(0.6, 1.0); ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0]); ax.set_ylim(-0.6, len(MODELS) - 0.4)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False); ax.set_xlabel("Forecast P(signal on)")
hs = [Line2D([], [], ls="none", marker="o", ms=4.8, mfc="white", mec=NAVY, label="supplied after-A history"),
      Line2D([], [], ls="none", marker="o", ms=4.8, color=NAVY, label="supplied A and B"),
      Line2D([], [], color=INK, lw=0.8, label="exact 0.800"), Line2D([], [], color=MUTED, lw=0.8, ls=(0, (3, 2)), label="exact 16/17 (independent)")]
fig.text(0.36, 0.975, "Recorded model forecasts on supplied histories", fontsize=8.4, color=MUTED, va="top")
fig.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.34, 0.0), ncol=2, frameon=False, fontsize=8.0, handletextpad=0.3, columnspacing=1.0, labelcolor=MUTED)
save(fig, "fig5-duplicate")

# 6 calibration and efficiency
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.9)); fig.subplots_adjust(left=0.09, right=0.98, top=0.86, bottom=0.17, wspace=0.32)
a1.plot([0, 1], [0, 1], color=RULE, lw=0.8)
for a in MODELS[1:]:
    c = A[a]["calibration"]; hl = a == "rl-271"
    FIG.setdefault("fig6_reliability", []).append([a, [[b["prediction"], b["frequency"]] for b in c]])
    a1.plot([b["prediction"] for b in c], [b["frequency"] for b in c], "-o", ms=2.4 if not hl else 3.2, lw=0.7 if not hl else 1.2,
            color=NAVY if hl else PALE, zorder=3 if hl else 2, label="Altair" if hl else None)
a1.set_xlim(0, 1); a1.set_ylim(0, 1); a1.set_xlabel("Mean forecast in bin"); a1.set_ylabel("Observed frequency")
a1.set_title("Reliability, structural OOD (10 bins)", fontsize=8.6, loc="left", color=INK)
a1.text(0.03, 0.93, "Altair (navy); other five adapters (pale)", fontsize=8.0, color=MUTED, transform=a1.transAxes, va="top")
for a in MODELS[1:] + ["control-prior", "control-exact", "control-greedy", "control-fixed", "control-random"]:
    sym = a.startswith("control")
    FIG.setdefault("fig6_spend", []).append([a, A[a]["spend"], A[a]["brier"]])
    a2.plot(A[a]["spend"], A[a]["brier"], "s" if sym else "o", ms=4.2, color=MUTED if sym else NAVY)
    dx, dy, ha = {"rl-271": (-5, -9, "right"), "rl-173": (5, 3, "left")}.get(a, (4, 2, "left"))
    if sym or a == "rl-271": a2.annotate(NAME[a].replace(" acquisition", ""), (A[a]["spend"], A[a]["brier"]), xytext=(dx, dy), textcoords="offset points", fontsize=8.0, color=INK, ha=ha)
a2.set_xlabel("Mean evidence credits spent per episode"); a2.set_ylabel("Brier score (lower is better)")
a2.set_title("Spend versus forecast error, structural OOD", fontsize=8.6, loc="left", color=INK)
a2.set_xlim(-0.1, 2.9)
save(fig, "fig6-calibration-efficiency")
(OUT / "figure-data.json").write_text(json.dumps(FIG, indent=1) + "\n")
print("figures ok", sorted(p.name for p in OUT.glob("*.svg")))
