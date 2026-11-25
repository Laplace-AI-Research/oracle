"""Precommit model selection, ceilings and inference settings before dev selection."""

import json
from hashlib import sha256

from .benchmark import BUDGETS
from .hosted import CONTEXT, RANK
from .learning import INSTRUCTION, MODEL, REVISION, TOKENIZER_SHA
from .panels import HOME, save
from .sft import BATCH, RATES, SEEDS


def freeze_design() -> dict:
    manifest_path = HOME / "manifest.json"
    data = {
        "design": "oracle-experiment-v1",
        "model": MODEL,
        "model_revision_public": REVISION,
        "lora_rank": RANK,
        "train_attn": True,
        "train_unembed": True,
        "train_mlp": False,
        "decoding": {
            "dev_eval_temperature": 0,
            "rl_temperature": 1,
            "top_p": 1,
            "top_k": -1,
            "effort": 0,
            "sample_seed": 173,
            "prefill_final_channel": True,
            "delimiter": "<|end_message|>",
        },
        "tokenizer": TOKENIZER_SHA,
        "instruction_sha256": sha256(INSTRUCTION.encode()).hexdigest(),
        "manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
        "teacher": json.loads(
            (HOME / "development" / "teacher-summary.json").read_bytes()
        ),
        "budgets": BUDGETS,
        "context_cap": CONTEXT,
        "tokens_per_turn": 128,
        "tokens_per_episode": 512,
        "evidence_weight": 0.08,
        "token_weight": 0.02,
        "seeds": SEEDS,
        "lr_sweep_on_first_seed": RATES,
        "sft_batch": BATCH,
        "checkpoint_fractions": [0.25, 0.5, 0.75, 1.0],
        "selection": "valid rate >= .99 on all 256 dev worlds, i%4 budget in canonical order; "
        "maximum mean net reward, then fewer mean output tokens, earlier quarter, lower lr",
        "replicates": "repeat selected lr for two independent seeds; select quarter on same dev rule",
        "rl": {
            "updates": 32,
            "worlds_per_update": 16,
            "rollouts_per_world": 4,
            "lr": 0.00003,
            "snapshot_per_update": True,
            "objective": "LOO within world, token-sum, equal trajectories",
            "selection": "final update including gradient-free zero-signal steps",
        },
        "evaluation": {
            "primary": "RL minus SFT on structural OOD; equal family, budget, seed",
            "practical_effect": 0.01,
            "bootstrap_replicates": 4000,
            "bootstrap_seed": 781,
            "design": "all budgets, all arms, same world/noise, cluster worlds within families",
            "size_rule": "estimate n per family from dev proxy paired variance, target "
            "95% half-width .01, floor 64, cap available by family before unseal",
        },
        "costs": {
            "token_prices_usd": 0,
            "storage_rate_usd_gb_month": 0,
            "max_qualification_updates": 1,
            "max_sft_runs": 4,
            "max_rl_updates": 96,
            "max_saved_checkpoint_count_before_next_write": 95,
            "max_observed_storage_bytes_before_next_write": 95_000_000_000,
        },
    }
    save(HOME / "design.json", data)
    return data


if __name__ == "__main__":
    freeze_design()
