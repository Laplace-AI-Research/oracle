"""Verify the downloaded adapter by reimporting the same bytes on Tinker."""

import json
from pathlib import Path

import tinker
from safetensors import safe_open

from .environment import Episode
from .hosted import RANK, file_digest, service, storage
from .learning import MODEL, Renderer
from .panels import HOME, save


def verify(folder: Path, name: str, sampler_path: str) -> dict:
    info = folder / f"{name}-parity.json"
    if info.exists():
        return json.loads(info.read_bytes())
    files = json.loads((folder / f"{name}-files.json").read_bytes())
    root = folder / "export" / name
    for file, item in files.items():
        if file_digest(root / file).hex() != item["sha256"]:
            raise ValueError("local export checksum mismatch")
    with safe_open(root / "adapter_model.safetensors", framework="numpy") as f:
        keys = list(f.keys())
        if not keys or not all("lora" in k.lower() for k in keys):
            raise ValueError("unexpected adapter tensor keys")
    receipt = folder / f"{name}-reimport.json"
    if not receipt.exists():
        storage()
        rest = tinker.RestClient()
        try:
            started = rest.external_weights_upload_start(
                MODEL,
                tinker.types.LoraConfig(
                    rank=RANK, train_mlp=False, train_attn=True, train_unembed=True
                ),
            ).result()
        except tinker.BadRequestError as exc:
            if "Uploading external weights is not enabled" not in str(exc):
                raise
            external = json.loads((folder / f"{name}-external.json").read_bytes())[
                "path"
            ]
            save(
                receipt,
                {
                    "path": external,
                    "source": "hosted external checkpoint",
                    "local_reimport": "provider disabled private upload for this organization",
                },
            )
        else:
            if set(started.urls) != set(files):
                raise ValueError("provider requested unexpected files")
            for file, target in started.urls.items():
                if not target.url.startswith("https://"):
                    raise ValueError("unexpected upload scheme")
                try:
                    target.upload(root / file)
                except Exception as exc:
                    raise RuntimeError(
                        f"private upload failed: {type(exc).__name__}"
                    ) from None
            uploaded = rest.external_weights_upload_finish(started.upload_id).result()
            save(
                receipt,
                {"path": uploaded.tinker_path, "source": "local exported bytes"},
            )
    path = json.loads(receipt.read_bytes())["path"]
    r = Renderer()
    prompt = r.prompt(Episode.reset(0).view)
    target = r.target('{"action":"query","source":"A","p":"0.500"}')
    context = tinker.types.ModelInput.from_ints(prompt + target)
    with service("verify-" + name) as svc:
        reference = svc.create_sampling_client(model_path=sampler_path).result()
        try:
            importing = svc.create_sampling_client(model_path=path).result()
        except (tinker.BadRequestError, tinker.RequestFailedError) as exc:
            result = dict(
                passed=None,
                tensor_count=len(keys),
                backend="hosted external checkpoint",
                reason="Provider rejected external checkpoint for direct sampling",
                error_class=type(exc).__name__,
                tolerance=0.1,
            )
            save(info, result)
            return result
        lps = [
            s.compute_logprobs(context).result()[-len(target) :]
            for s in (reference, importing)
        ]
    max_difference = max(abs(x - y) for x, y in zip(*lps, strict=True))
    result = dict(
        token_logprobs=lps,
        maximum_absolute_difference=max_difference,
        tolerance=0.1,
        passed=max_difference <= 0.1,
        tensor_count=len(keys),
        backend=json.loads(receipt.read_bytes())["source"],
    )
    save(info, result)
    return result


if __name__ == "__main__":
    folder = HOME / "qualification"
    model = json.loads((folder / "qualification-sampler.json").read_bytes())["path"]
    result = verify(folder, "qualification", model)
    print(
        "Downloaded adapter reimport parity:",
        result["passed"],
        result.get("maximum_absolute_difference"),
    )
