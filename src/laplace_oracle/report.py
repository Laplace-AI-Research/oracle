"""Build the private research and artifact cards from completed measurements."""

import json
from pathlib import Path

from .analysis import analyze
from .archive import inventory, source_snapshot
from .benchmark import BUDGETS, network
from .hosted import file_digest
from .learning import MODEL, REVISION, SEEDS, TOKENIZER_SHA
from .model_names import MODEL_NAMES
from .panels import HOME, load_panel, save, write_once


def read(path):
    return json.loads(path.read_bytes())


def markdown(path: Path, lines: list[str]):
    write_once(path, ("\n".join(lines) + "\n").encode())


def named_models(frozen, verified):
    by_sampler = {m["hosted"]["sampler"]: m for m in verified}
    names = {"base": "Inkling 2 Mini (base)"}
    ordered = []
    for seed in SEEDS:
        for stage in ("sft", "rl"):
            arm = f"{stage}-{seed}"
            model = by_sampler[frozen["arms"][arm]]
            name = MODEL_NAMES[arm]
            if (
                model["hosted"]["seed"] != seed
                or frozen["adapter_sha256"][arm]
                != model["files"]["adapter_model.safetensors"]["sha256"]
            ):
                raise ValueError("model name does not match frozen seed or weights")
            names[arm] = names[model["name"]] = name
            ordered.append(dict(**model, display_name=name, evaluation_arm=arm))
    return ordered, names


def model_catalog(folder, models):
    lines = [
        "# Laplace Oracle model directory",
        "",
        "Lyra, Aquila, and Cygnus are the supervised models. Their descendants Vega, Altair, and Deneb each received 32 additional reinforcement-learning updates.",
        "",
        "| Model | Exact checkpoint | Local weights |",
        "| --- | --- | --- |",
    ]
    for m in models:
        lines.append(
            f"| {m['display_name']} | `{m['name']}` | [Adapter weights](../{m['local']}/adapter_model.safetensors) |"
        )
    lines.extend(
        [
            "",
            "The inventory records the hosted sampler, optimizer state, and SHA-256 of each local file. [Model inventory](model-inventory.json)",
        ]
    )
    markdown(folder / "model-directory.md", lines)
    save(folder / "model-inventory.json", models)


def plots(card: dict, folder: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "base": "Inkling 2 Mini (base)",
        "sft": "Supervised models",
        "rl": "RL descendants",
    }
    colors = {"base": "#54565a", "sft": "#27689f", "rl": "#b74b25"}
    for split in ("iid", "ood"):
        fig, grid = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
        axes = grid.flatten()
        for arm in labels:
            rows = []
            for tag in [arm] if arm == "base" else [f"{arm}-{s}" for s in SEEDS]:
                rows.extend(read(HOME / "evaluation" / split / f"{tag}.json"))
            from .analysis import summary

            stats = summary(rows)
            bins = stats["calibration"]
            axes[0].plot(
                [b["prediction"] for b in bins],
                [b["frequency"] for b in bins],
                marker=".",
                color=colors[arm],
                label=labels[arm],
            )
            per_budget = [
                summary([r for r in rows if r["budget"] == b]) for b in BUDGETS
            ]
            for xkey, ykey, ax in [
                ("spend", "brier", axes[1]),
                ("tokens", "brier", axes[2]),
                ("spend", "all_accuracy", axes[3]),
            ]:
                ax.plot(
                    [b[xkey] for b in per_budget],
                    [b[ykey] for b in per_budget],
                    color=colors[arm],
                    marker="o",
                    label=labels[arm],
                )
        axes[0].plot([0, 1], [0, 1], ":", color="#999999")
        axes[0].set(
            xlabel="Mean forecast",
            ylabel="Observed frequency",
            xlim=(0, 1),
            ylim=(0, 1),
        )
        axes[1].set(xlabel="Mean credits spent", ylabel="All-attempt Brier loss")
        axes[2].set(xlabel="Mean generated tokens", ylabel="All-attempt Brier loss")
        axes[3].set(
            xlabel="Mean credits spent", ylabel="All-attempt threshold accuracy"
        )
        axes[0].legend(fontsize=8)
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.15)
        fig.suptitle(
            "Structural holdout" if split == "ood" else "In-distribution holdout"
        )
        fig.savefig(folder / f"{split}-calibration-efficiency.png", dpi=170)
        plt.close(fig)


def produce():
    folder = HOME / "report"
    folder.mkdir(exist_ok=True, parents=True)
    scorecard = analyze()
    models = inventory()
    if len(models) != 2 * len(SEEDS):
        raise ValueError("incomplete verified SFT/RL model family")
    source_receipt = folder / "reported-source.json"
    if source_receipt.exists():
        snap = read(source_receipt)
        if file_digest(HOME / snap["zip"]).hex() != snap["sha256"]:
            raise ValueError("reported source snapshot checksum changed")
    else:
        snap = source_snapshot()
        save(HOME / "archive" / f"manifest-{snap['sha256']}.json", snap)
        save(source_receipt, snap)
    freeze = read(HOME / "evaluation-freeze.json")
    models, names = named_models(freeze, models)
    model_catalog(folder, models)
    manifest = read(HOME / "manifest.json")
    teacher = read(HOME / "development" / "teacher-summary.json")
    lines = [
        "# Oracle dataset card",
        "",
        "Private synthetic benchmark v1 for budgeted binary forecasts.",
        "",
        "| Partition | Cases | Positive targets | Families | SHA-256 |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for split, spec in manifest["splits"].items():
        cases = load_panel(split, evaluation=split in ("iid", "ood"))
        positive = sum(network(c.family, c.root).draw(c.root).y for c in cases)
        lines.append(
            f"| {split} | {len(cases)} | {positive} | {spec['families']} | `{spec['sha256']}` |"
        )
    lines += [
        "",
        f"The {teacher['turns']} training turns use the exact evidence-only dynamic program. "
        "Public inputs omit seeds, future readings, posterior labels and target outcomes. "
        "Each split has a separate random root bank. Each topology signature canonicalizes "
        "role-preserving node permutations and parent order. The audit also checked parameter "
        "and instance duplication. Sealed worlds are available only to the frozen evaluation.",
        "",
        f"The private source archive has SHA-256 `{snap['sha256']}`. "
        "The source, registry, preparation command and pinned dependency list are in that archive. "
        "Exact regeneration requires the private root bank. Template similarity to base-model "
        "pretraining is unknown. The full dataset remains private and is excluded from the source-and-report release. Included aggregate data use CC-BY-4.0; see docs/licensing.md.",
    ]
    markdown(folder / "dataset-card.md", lines)
    lines = [
        "# Laplace Oracle model card",
        "",
        f"Base model `{MODEL}`. The public tokenizer revision "
        f"is `{REVISION}`, with token table SHA-256 `{TOKENIZER_SHA}`. "
        "The provider does not expose a separate immutable serving-weight revision here.",
        "",
        "All adapters use rank 16 with attention and unembedding trainable. "
        "The SFT sweep uses cross-entropy on assistant tokens and the end delimiter. "
        "RL uses leave-one-out advantages with a fresh sampler for each batch and an "
        "importance-sampled sequence sum. See design.json for exact hyperparameters.",
        "",
        "| Model | Exact checkpoint | Verified local adapter directory | Hosted sampler |",
        "| --- | --- | --- | --- |",
    ]
    for m in models:
        lines.append(
            f"| {m['display_name']} | `{m['name']}` | `{m['local']}` | `{m['hosted']['sampler']}` |"
        )
    lines += [
        "",
        "The inventory contains optimizer-bearing resume paths and hashes for every local adapter. "
        "Use the private demo entry point with a checkpoint name. Every run used the same public "
        "effort-zero final-channel renderer. The active free-tier provider accepted training, sampling "
        "and external export. Numerical parity with a standalone local base-model runtime is unverified.",
        "",
        "The base model card identifies Apache-2.0 and the provider's model use policy. "
        "Adapters remain private and excluded from the source-and-report release; any public model distribution is a separate owner-authorized decision with applicable terms and notices. Intended use is synthetic forecasting research. "
        "These measurements concern the tested families and budgets.",
    ]
    lines.extend(
        [
            "",
            "## Measured training usage",
            "",
            "| SFT arm | Updates | Shifted input positions | Supervised positions |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    training = {}
    for root in sorted((HOME / "models").glob("sft-*")):
        receipts = [read(p) for p in root.glob("attempts/*/updated-*.json")]
        item = dict(
            updates=len(receipts),
            inputs=sum(r["input_positions"] for r in receipts),
            targets=sum(r["active_positions"] for r in receipts),
        )
        training[root.name] = item
        lines.append(
            f"| {root.name} | {item['updates']} | {item['inputs']} | {item['targets']} |"
        )
    lines.extend(
        [
            "",
            "| RL seed | Trajectories | Optimizer steps | Zero-signal groups | Generated tokens |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for seed in SEEDS:
        root = HOME / "models" / f"rl-{seed}"
        steps = [read(p) for p in root.glob("attempts/*/updated-*.json")]
        replays = [read(p) for p in root.glob("recoveries/*/replayed-*.json")]
        superseded = []
        for decision in sorted((root / "recoveries").glob("superseded-*.json")):
            recovery = read(decision)
            source = root / "attempts" / recovery["attempt"]
            superseded.extend(
                read(source / f"updated-{i}.json")
                for i in range(recovery["begin"], recovery["end"])
            )
        item = dict(
            final_lineage_batches=read(root / "final.json")["updates"],
            superseded_training_trajectories=sum(r["n"] for r in superseded),
            superseded_generated_tokens=sum(r["tokens"] for r in superseded),
            optimizer_replay_steps=sum(bool(m) for m in replays),
            replay_input_positions=sum(m.get("input_positions", 0) for m in replays),
            batches=len(steps),
            trajectories=sum(r["n"] for r in steps),
            optimizer_steps=sum(bool(r["metrics"]) for r in steps),
            zero_signal_groups=sum(r["zero_groups"] for r in steps),
            generated_tokens=sum(r["tokens"] for r in steps),
            valid=sum(r["reasons"].get("stop", 0) for r in steps),
        )
        training[root.name] = item
        lines.append(
            f"| {seed} | {item['trajectories']} | {item['optimizer_steps']} | "
            f"{item['zero_signal_groups']} | {item['generated_tokens']} |"
        )
    lines.append(
        "\nThe table counts updates on original trajectories. Additional optimizer executions "
        "for interrupted-state recovery appear separately in training-usage.json. A divergent "
        "historical replay ends before that optimizer step. Fresh trajectories after a restart "
        "are included in the table, and superseded trajectories are counted separately in the JSON. "
        "Each delivered RL model has 32 scheduled batches in its final lineage."
    )
    save(folder / "training-usage.json", training)
    amendment = HOME / "provider" / "storage-authorization-v2.json"
    if amendment.is_file():
        cap = read(amendment)["original_preflight"]["ceiling_usd_month"]
        lines.extend(
            [
                "",
                f"The operator authorized Paid checkpoint retention with a total ceiling of "
                f"${cap:.2f}/month before sealed evaluation. The base model SKU was pinned to free "
                "training and sampling. Account storage projections are gross estimates before credits.",
            ]
        )
    markdown(folder / "model-card.md", lines)
    lines = [
        "# Laplace Oracle experiment",
        "",
        "Primary comparison is the paired change in mean net reward after RL on structural holdouts. "
        "Larger reward is better. The preregistered practical effect is +0.010.",
        "",
        "The six Laplace Oracle adapters form three pairs of supervised models (SFT) and their RL descendants "
        "(SFT+RL). Oracle Vega descends from Oracle Lyra, Oracle Altair from Oracle Aquila, and Oracle Deneb from Oracle Cygnus. The [model directory](model-directory.md) links every name to its checkpoint and weights.",
        "",
        "| Panel | RL minus SFT | 95% world-cluster interval | 95% world-and-seed interval |",
        "| --- | ---: | ---: | ---: |",
    ]
    for split in ("ood", "iid"):
        d = scorecard[split]["primary"]
        lines.append(
            f"| {split.upper()} | {d['delta']:+.5f} | [{d['ci_world'][0]:+.5f}, "
            f"{d['ci_world'][1]:+.5f}] | [{d['ci_world_seed'][0]:+.5f}, "
            f"{d['ci_world_seed'][1]:+.5f}] |"
        )
    lines += [
        "",
        "Each world is paired across checkpoints and all four budgets. Families receive equal "
        "weight. The first interval conditions on the selected seeds. The second resamples seeds "
        "as well as worlds. Both use 4,000 draws and condition on the specified family registry.",
        "",
        "| OOD arm | Episodes | Valid | Mean reward | Brier | Credits | Generated tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    arms = scorecard["ood"]["arms"]
    order = [
        "base",
        *(m["evaluation_arm"] for m in models),
        *(n for n in arms if n.startswith("control-")),
    ]
    for name in order:
        arm = arms[name]
        tok = f"{arm['tokens']:.1f}" if "tokens" in arm else "symbolic"
        lines.append(
            f"| {names.get(name, name.removeprefix('control-').replace('_', ' '))} | {arm['attempts']} | {arm['valid_rate']:.1%} | {arm['reward']:.5f} | "
            f"{arm['brier']:.5f} | {arm['spend']:.3f} | {tok} |"
        )
    lines += [
        "",
        "Symbolic utility uses zero token penalty. The all-evidence diagnostic receives every reading "
        "without acquisition charges. The machine-readable scorecard gives evidence-only model utility, "
        "all-attempt and valid-only scores, stopping regret, source-choice regret, posterior error, "
        "calibration, resource distributions and family/budget slices.",
        "",
        f"The frozen per-family evaluation counts were `{freeze['counts']}`.",
        "",
        "![OOD calibration and efficiency](ood-calibration-efficiency.png)",
        "",
        "![IID calibration and efficiency](iid-calibration-efficiency.png)",
    ]
    lines.extend(
        [
            "",
            "### Effects within each model pair",
            "",
            "| Supervised model | RL descendant | IID reward change | Structural OOD reward change |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    for seed in SEEDS:
        lines.append(
            f"| {names[f'sft-{seed}']} | {names[f'rl-{seed}']} | "
            f"{scorecard['iid']['primary']['by_seed'][seed]:+.5f} | "
            f"{scorecard['ood']['primary']['by_seed'][seed]:+.5f} |"
        )
    lines.extend(
        [
            "",
            "### Structural holdout by family",
            "",
            "| Mechanism | Worlds | RL reward change | 95% world interval |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for family, entry in scorecard["ood"]["primary"]["by_family"].items():
        lines.append(
            f"| {family} | {entry['worlds']} | {entry['delta']:+.5f} | "
            f"[{entry['ci'][0]:+.5f}, {entry['ci'][1]:+.5f}] |"
        )
    primary = scorecard["ood"]["primary"]
    lo, hi = primary["ci_world_seed"]
    if lo > 0.01:
        interpretation = "The world-and-seed interval lies above the prespecified practical improvement."
    elif hi < 0:
        interpretation = "RL reduced net utility on these held-out families."
    elif lo > 0:
        interpretation = "The estimated improvement is positive. The interval includes effects below the practical threshold."
    else:
        interpretation = "The world-and-seed interval includes zero. These data leave the direction of the RL effect uncertain."
    lines.extend(
        [
            "",
            interpretation,
            "",
            "## Duplicate-reading diagnostic",
            "",
            "These fixed English-language histories use a 0.500 prior and a positive 80%-accurate sensor. "
            "The exact posterior is 0.800 both before and after purchasing its copy. The structural "
            "training panel expresses laws with conditional probability tables. Every model receives the "
            "instruction that a copied reading provides no new evidence. The fixture measures whether "
            "models apply this rule to both purchasing and probability reporting.",
            "",
            "| Checkpoint | Action after A | Report after A | Report after forced A and B |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    for name in ["base", *(m["name"] for m in models)]:
        fixtures = {
            x["fixture"]: x for x in read(HOME / "diagnostics" / f"{name}-summary.json")
        }
        one, two = fixtures["copy-11-1"], fixtures["copy-11-2"]
        decision = (
            ("query " + one["query"] if one["query"] else "stop")
            if one["valid"]
            else "invalid"
        )
        lines.append(f"| {names[name]} | {decision} | {one['p']} | {two['p']} |")
    lines.extend(
        [
            "",
            "## Development selection and secondary controls",
            "",
            "| Seed | Selected quarter | Learning rate | Valid episodes | Mean reward |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for seed in SEEDS:
        selected = read(HOME / "selection" / str(seed) / "selected.json")
        lines.append(
            f"| {seed} | {selected['quarter']} | {selected['lr']} | "
            f"{selected['valid']:.2%} | {selected['reward']:.6f} |"
        )
    staged_file = HOME / "secondary" / "curriculum" / "sft-173-lr100-curriculum-q4.json"
    if staged_file.exists():
        staged = read(staged_file)
        mixed = read(HOME / "selection" / "173" / "sft-173-lr100-q4.json")
        lines.extend(
            [
                "",
                f"With identical training examples, seed, learning rate and update count, "
                f"the staged full-epoch checkpoint averaged {staged['reward']:.6f} on development. "
                f"The shuffled checkpoint averaged {mixed['reward']:.6f}. This comparison uses one seed.",
            ]
        )
    lines.extend(
        [
            "",
            "The information-control records compare fixed histories under supplied versus hidden "
            "sensor fidelity and permuted source names. The hidden-fidelity reference integrates over "
            "the stated prior. The scorecard also rescores fixed trajectories with each of the evidence and token penalties removed separately. "
            "A variable-loop model was outside the verified free-tier runtime.",
            "",
            "Each bootstrap conditions on the two held-out mechanisms. Template dependence, sample size "
            "and differences across the three fine-tuning seeds constrain generalization. Private upload "
            "was disabled by the provider. The downloaded adapters were verified by checksum. Hosted "
            "sampling and optimizer restore were exercised separately.",
        ]
    )
    matched = read(HOME / "diagnostics" / "matched-holdout" / "summary.json")
    lines.extend(
        [
            "",
            "## Belief reporting on identical held-out histories",
            "",
            "A fixed reference policy buys the cheapest affordable source once at budget four. "
            "The policy reports the pre-purchase prior in the public history. The seven model arms then see "
            "identical public prompts on the first 16 worlds per family. All-attempt error assigns one to invalid output.",
            "",
            "| OOD arm | Valid forecasts | Valid posterior MSE | All-attempt error |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for arm, m in matched["ood"].items():
        mse = f"{m['valid_posterior_mse']:.6f}" if m["valid"] else "unavailable"
        lines.append(
            f"| {names[arm]} | {m['valid']}/{m['n']} | {mse} | {m['all_attempt_error']:.6f} |"
        )
    replay = [
        read(HOME / "archive" / f"verified-{partition}.json")
        for partition in ("iid", "ood")
    ]
    episodes = sum(r["episodes"] for partition in replay for r in partition.values())
    tokens = sum(
        r["generated_tokens"] for partition in replay for r in partition.values()
    )
    storage = read(HOME / "provider" / "retained-after-six-exports.json")
    lines.extend(
        [
            "",
            "## Verification and resources",
            "",
            f"Independent offline replay reconstructed {episodes:,} held-out model episodes "
            f"and {tokens:,} generated tokens. The frozen model directory and archive include the "
            "sampler paths, optimizer states, token receipts and local weight checksums.",
            "",
            f"After all exports, the account retained {storage['count']} checkpoints totaling "
            f"{storage['bytes'] / 1e9:.3f} GB. At the provider's gross storage rate of "
            f"${storage['rate']:.2f}/GB-month, the projected recurring amount was "
            f"${storage['projected_gross_usd_month']:.2f}/month. This estimate precedes credits and invoicing.",
        ]
    )
    markdown(folder / "research-report.md", lines)
    plots(scorecard, folder)


if __name__ == "__main__":
    produce()
