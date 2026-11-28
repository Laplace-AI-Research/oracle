"""Build the public-safe aggregate snapshot for the System Card from private study records.

Run only where the private records exist. The output files contain an allowlist of aggregates
and no hosted handles, raw traces, seed banks or sealed manifests.
usage: python make_snapshot.py PRIVATE_EXPERIMENT_DIR OUT_DATA_DIR
"""
import hashlib, json, pathlib, sys

PRIV, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
NAMES = {"base": "Inkling 2 Mini base", "sft-173": "Lyra", "rl-173": "Vega", "sft-271": "Aquila",
         "rl-271": "Altair", "sft-389": "Cygnus", "rl-389": "Deneb", "control-prior": "Prior only",
         "control-exact": "Exact acquisition", "control-greedy": "Greedy", "control-fixed": "Fixed",
         "control-random": "Random", "control-all_evidence": "All evidence (privileged)"}
ARM_KEYS = ["attempts", "valid", "valid_rate", "reward", "evidence_only_reward", "zero_evidence_penalty_reward",
            "brier", "valid_brier", "exact_readout_brier", "posterior_mse", "ece", "binned_resolution", "sharpness",
            "logloss", "accuracy", "spend", "purchases", "tokens", "stop_at_reset", "voluntary_stops", "forced_stops",
            "early_regret", "late_regret", "source_regret", "full_nonzero_budget"]
DIAG = {"base": "base-summary.json", "sft-173": "sft-173-lr200-q3-summary.json", "rl-173": "rl-173-u32-summary.json",
        "sft-271": "sft-271-lr200-q3-summary.json", "rl-271": "rl-271-u32-summary.json",
        "sft-389": "sft-389-lr200-q4-summary.json", "rl-389": "rl-389-u32-summary.json"}
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
pick = lambda d: {k: d[k] for k in ARM_KEYS if k in d}

score_p = PRIV / "report/scorecard.json"; design_p = PRIV / "design.json"; freeze_p = PRIV / "evaluation-freeze.json"
usage_p = PRIV / "report/training-usage.json"; audit_p = PRIV / "report/adapter-audit.json"
sc, design, freeze = (json.loads(p.read_text()) for p in (score_p, design_p, freeze_p))
usage, audit = json.loads(usage_p.read_text()), json.loads(audit_p.read_text())

panels = {}
for panel in ("iid", "ood"):
    P = sc[panel]
    panels[panel] = {
        "arms": {a: dict(pick(v), name=NAMES[a], calibration=v.get("calibration", [])) for a, v in P["arms"].items()},
        "by_family": {a: {f: pick(x) for f, x in v.items()} for a, v in P["by_family"].items()},
        "by_budget": {a: {b: pick(x) for b, x in v.items()} for a, v in P["by_budget"].items()},
        "label_shuffled_brier": P["label_shuffled_brier"],
        "primary": P["primary"], "posterior_integrated_secondary": P["posterior_integrated_secondary"],
    }
results = {
    "schema": "oracle-system-card-results-v1",
    "units": {"reward": "mean net reward per episode", "spend": "evidence credits", "tokens": "sampled output tokens per episode"},
    "reward": {"brier": "-(p-y)^2", "evidence_weight": design["evidence_weight"], "evidence_scale": 8,
               "token_weight": design["token_weight"], "token_scale": design["tokens_per_episode"], "invalid_reward": -2.1},
    "design": {k: design[k] for k in ("budgets", "seeds", "lora_rank", "train_attn", "train_mlp", "train_unembed",
                                      "tokens_per_episode", "tokens_per_turn", "context_cap", "sft_batch",
                                      "lr_sweep_on_first_seed", "selection", "model", "model_revision_public")},
    "costs": {k: design["costs"][k] for k in ("max_sft_runs", "max_rl_updates")},
    "decoding": design["decoding"], "rl": design["rl"], "evaluation": design["evaluation"],
    "teacher": {k: design["teacher"][k] for k in ("turns", "actions", "target_tokens", "max_context")},
    "allocation": {"counts": freeze["counts"], "rule": freeze["rule"], "budgets": freeze["budgets"]},
    "training_usage": usage,
    "adapter_audit": audit,
    "arm_names": NAMES,
    "panels": panels,
    "provenance": {"scorecard_sha256": sha(score_p), "design_sha256": sha(design_p), "freeze_sha256": sha(freeze_p),
                   "training_usage_sha256": sha(usage_p), "adapter_audit_sha256": sha(audit_p)},
}
diag = {"schema": "oracle-system-card-diagnostic-v1", "fixture": {"prior": 0.5, "hit_if_on": 0.8, "hit_if_off": 0.2},
        "note": "Fixed-history diagnostics, outside the 23,408 primary episodes.", "arms": {}, "provenance": {}}
for arm, fn in DIAG.items():
    p = PRIV / "diagnostics" / fn; rows = {r["fixture"]: r for r in json.loads(p.read_text())}
    keep = ["copy-11-0", "copy-11-1", "copy-11-2", "independent-11-0", "independent-11-1", "independent-11-2"]
    diag["arms"][arm] = {"name": NAMES[arm], "records": {k: {f: rows[k][f] for f in ("p", "query", "truth", "valid", "tokens")} for k in keep if k in rows}}
    diag["provenance"][arm] = sha(p)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "results-public.json").write_text(json.dumps(results, indent=1, sort_keys=True) + "\n")
(OUT / "diagnostic-public.json").write_text(json.dumps(diag, indent=1, sort_keys=True) + "\n")
print("ok", sha(OUT / "results-public.json")[:12], sha(OUT / "diagnostic-public.json")[:12])
