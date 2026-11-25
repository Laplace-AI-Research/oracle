"""Tinker transport for the single zero-price model used by this experiment."""

import json
import os
import shutil
import time
from hashlib import sha256
from math import exp, isclose, isfinite
from pathlib import Path

import requests
import tinker
from tinker import types

from .learning import MODEL, Positions, Renderer
from .panels import save

RANK = 16
SEED = 173
CONTEXT = 4096


def service(name: str) -> tinker.ServiceClient:
    if os.environ.get("ORACLE_BACKEND", "tinker") != "tinker":
        raise ValueError("hosted operation disabled by ORACLE_BACKEND")
    if os.environ.get("ORACLE_TINKER_MODEL", MODEL) != MODEL:
        raise ValueError("only the pinned free-tier Tinker model is allowed")
    cap = tinker.RestClient().get_server_capabilities().result()
    if not any(
        m.model_name == MODEL and m.trainable and m.sampleable
        for m in cap.supported_models
    ):
        raise RuntimeError("free model unavailable")
    return tinker.ServiceClient(
        display_name="Laplace Oracle / " + name,
        project_id=os.getenv("ORACLE_TINKER_PROJECT") or None,
        user_metadata={"experiment": "laplace-oracle-v1", "stage": name},
    )


def storage() -> dict:
    data = tinker.AdminClient().get_current_checkpoint_storage_usage().result()
    n = sum(x.checkpoint_count for x in data.data)
    size = sum(x.size_bytes for x in data.data)
    rate = data.effective_rate_usd_per_gigabyte_month
    if os.environ.get("ORACLE_STORAGE_CAP_USD_MONTH") == "1.50" and rate == 0.10:
        rest = tinker.RestClient()
        me = rest.whoami().result()
        page = rest.list_user_checkpoints(limit=100).result()
        if (page.cursor and page.cursor.total_count != len(page.checkpoints)) or any(
            c.size_bytes is None for c in page.checkpoints
        ):
            raise RuntimeError("incomplete checkpoint size inventory")
        other = [
            x
            for x in data.data
            if not (
                x.org_user_urn == me.user_urn or (me.email and x.user_email == me.email)
            )
        ]
        size = max(
            size,
            sum(x.size_bytes for x in other)
            + sum(c.size_bytes for c in page.checkpoints),
        )
        n = max(n, sum(x.checkpoint_count for x in other) + len(page.checkpoints))
        # Three concurrent seeds can each persist a 157 MB state, 53 MB sampler and 53 MB export.
        projected = (size + 1_000_000_000) * rate / 1e9
        if projected > 1.50 or n >= 96:
            raise RuntimeError("checkpoint retention would exceed authorized headroom")
        return {"count": n, "bytes": size, "rate": rate, "ceiling_usd_month": 1.50}
    # The metering response can report zero on an empty account of either plan.
    if not n and os.getenv("ORACLE_VERIFIED_FREE_STORAGE_PLAN") != "1":
        raise RuntimeError(
            "empty usage cannot verify the account plan; check Billing / Balance"
        )
    if (
        data.effective_rate_usd_per_gigabyte_month != 0
        or n >= 96
        or size >= 95_000_000_000
    ):
        raise RuntimeError("insufficient verified free storage for this checkpoint")
    return {
        "count": n,
        "bytes": size,
        "rate": data.effective_rate_usd_per_gigabyte_month,
    }


def trainer(svc, seed: int = SEED):
    return svc.create_lora_training_client(
        base_model=MODEL,
        rank=RANK,
        seed=seed,
        train_attn=True,
        train_mlp=False,
        train_unembed=True,
    ).result()


def datum(pos: Positions) -> types.Datum:
    values = {"target_tokens": types.TensorData(pos.targets, dtype="int64")}
    if pos.logprobs is None:
        values["weights"] = types.TensorData(pos.weights, dtype="float32")
    else:
        values["advantages"] = types.TensorData(pos.weights, dtype="float32")
        values["logprobs"] = types.TensorData(pos.logprobs, dtype="float32")
    return types.Datum(types.ModelInput.from_ints(pos.inputs), values)


def update(
    client,
    examples: list[Positions],
    lr: float,
    loss: str,
    *,
    replay_reference: dict | None = None,
) -> dict:
    if not examples or max(len(p.inputs) for p in examples) >= CONTEXT:
        raise ValueError("empty or overlong training batch")
    start = time.monotonic()
    out = client.forward_backward([datum(p) for p in examples], loss).result()
    if not out.metrics or not all(isfinite(float(x)) for x in out.metrics.values()):
        raise RuntimeError("missing or nonfinite loss metrics")
    reduction = {}
    if loss == "importance_sampling":
        predicted_loss = 0.0
        ratios = []
        for pos, result in zip(examples, out.loss_fn_outputs, strict=True):
            target_lp = result["logprobs"].tolist()
            for lp, old, adv in zip(target_lp, pos.logprobs, pos.weights, strict=True):
                if adv:
                    ratio = exp(lp - old)
                    ratios.append(ratio)
                    predicted_loss -= ratio * adv
        observed = out.metrics["loss:sum"]
        if not isclose(predicted_loss, observed, abs_tol=0.0005, rel_tol=0.002):
            raise RuntimeError(
                f"importance-sampling reduction mismatch: {predicted_loss} vs {observed}"
            )
        reduction = dict(
            reconstructed_sum=predicted_loss,
            returned_sum=observed,
            ratio_mean=sum(ratios) / len(ratios),
            ratio_min=min(ratios),
            ratio_max=max(ratios),
        )
    if replay_reference is not None:
        for key in ("reconstructed_sum", "returned_sum", "ratio_min", "ratio_max"):
            if not isclose(
                reduction[key], replay_reference[key], abs_tol=0.0005, rel_tol=0.002
            ):
                raise RuntimeError(
                    f"replayed gradient diverged before optimizer step: {key}"
                )
    opt = client.optim_step(types.AdamParams(learning_rate=lr, eps=1e-8)).result()
    return {
        "metrics": out.metrics,
        "optimizer": opt.metrics,
        "reduction": reduction,
        "seconds": time.monotonic() - start,
        "input_positions": sum(len(p.inputs) for p in examples),
        "active_positions": sum(sum(x != 0 for x in p.weights) for p in examples),
    }


def sample_one(
    client,
    renderer: Renderer,
    prompt: list[int],
    allowance: int,
    temperature: float,
    seed: int,
) -> dict:
    if not 0 < allowance <= 128 or len(prompt) + allowance > CONTEXT:
        raise ValueError("invalid sampling budget")
    params = types.SamplingParams(
        max_tokens=allowance,
        temperature=temperature,
        top_p=1,
        top_k=-1,
        stop=[renderer.end],
        seed=seed,
    )
    start = time.monotonic()
    out = client.sample(types.ModelInput.from_ints(prompt), 1, params).result()
    sequence = out.sequences[0]
    ids = list(sequence.tokens)
    lps = sequence.logprobs
    if lps is None or len(lps) != len(ids) or not all(isfinite(x) for x in lps):
        raise RuntimeError("incomplete sampled token accounting")
    if len(ids) > allowance:
        raise RuntimeError("provider exceeded requested token cap")
    return dict(
        prompt=prompt,
        ids=ids,
        logprobs=list(lps),
        reason=sequence.stop_reason,
        sequence_id=sequence.sequence_id,
        seconds=time.monotonic() - start,
    )


def checkpoint(client, name: str, folder: Path) -> dict:
    storage()
    paths = {}
    for key, method in (
        ("state", client.save_state),
        ("sampler", client.save_weights_for_sampler),
    ):
        receipt = folder / f"{name}-{key}.json"
        if not receipt.exists():
            save(receipt, {"path": method(name).result().path})
        paths[key] = json.loads(receipt.read_bytes())["path"]
    return paths


def backup(rest, client, name: str, folder: Path) -> dict:
    """Save/download external files into a private directory and hash from disk."""
    storage()
    receipt = folder / f"{name}-external.json"
    if not receipt.exists():
        save(receipt, {"path": client.save_weights_external(name).result().path})
    path = json.loads(receipt.read_bytes())["path"]
    urls = rest.get_external_weights_urls(path).result().urls
    files = {}
    for filename, url in urls.items():
        relative = Path(filename)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not url.startswith("https://")
        ):
            raise ValueError("unexpected export location")
        dest = folder / "export" / name / relative
        dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not dest.exists():
            temp = dest.with_suffix(dest.suffix + ".part")
            h = sha256()
            with requests.get(url, stream=True, timeout=(20, 90)) as response:
                if response.status_code != 200:
                    raise RuntimeError(f"export download status {response.status_code}")
                with temp.open("wb") as out:
                    for chunk in response.iter_content(2**20):
                        if (
                            shutil.disk_usage(dest.parent).free
                            < len(chunk) + 512 * 2**20
                        ):
                            raise RuntimeError("insufficient local export space")
                        out.write(chunk)
                        h.update(chunk)
            if h.digest() != file_digest(temp):
                raise IOError("export reread checksum mismatch")
            os.replace(temp, dest)
        files[filename] = {
            "bytes": dest.stat().st_size,
            "sha256": file_digest(dest).hex(),
        }
    if not any(k.endswith((".safetensors", ".bin", ".pt")) for k in files):
        raise ValueError("export contains no recognizable weights")
    save(folder / f"{name}-files.json", files)
    return files


def file_digest(path: Path) -> bytes:
    h = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(2**20), b""):
            h.update(chunk)
    return h.digest()
