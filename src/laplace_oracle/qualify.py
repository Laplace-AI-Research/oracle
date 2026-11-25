"""Bounded free-tier qualification, retaining each completed operation privately."""

import json

import tinker

from .environment import Episode
from .hosted import (
    backup,
    checkpoint,
    datum,
    file_digest,
    sample_one,
    service,
    storage,
    trainer,
    update,
)
from .learning import MODEL, Renderer, shifted
from .panels import HOME, save
from .protocol import parse


def main() -> None:
    folder = HOME / "qualification"
    if (folder / "complete.json").exists():
        files = json.loads((folder / "qualification-files.json").read_bytes())
        for name, details in files.items():
            path = folder / "export" / "qualification" / name
            if (
                path.stat().st_size != details["bytes"]
                or file_digest(path).hex() != details["sha256"]
            ):
                raise ValueError("qualification backup no longer matches its manifest")
        print("Existing qualification backup verified from disk.")
        return
    r = Renderer()
    prompt = r.prompt(Episode.reset(0).view)
    target = r.target('{"action":"query","source":"A","p":"0.500"}')
    svc = service("qualification")
    if not (folder / "base-sample.json").exists():
        base = svc.create_sampling_client(base_model=MODEL).result()
        sampled = sample_one(base, r, prompt, 128, 1.0, 173)
        save(folder / "base-sample.json", sampled)
    storage()
    if not (folder / "qualification-sampler.json").exists():
        if (folder / "update.json").exists():
            raise RuntimeError(
                "qualification update already acknowledged; recover its checkpoint"
            )
        client = trainer(svc)
        metrics = update(client, [shifted(prompt, target)], 0.0001, "cross_entropy")
        save(folder / "update.json", metrics)
        checkpoint(client, "qualification", folder)
    paths = {
        k: json.loads((folder / f"qualification-{k}.json").read_bytes())["path"]
        for k in ("state", "sampler")
    }
    if not (folder / "trained-sample.json").exists():
        sampler = svc.create_sampling_client(model_path=paths["sampler"]).result()
        sample = sample_one(sampler, r, prompt, 128, 0, 173)
        save(folder / "trained-sample.json", sample)
    sample = json.loads((folder / "trained-sample.json").read_bytes())
    result = r.receipt(prompt, sample["ids"], sample["reason"])
    try:
        parse(result.final)
        valid = not result.truncated
    except ValueError:
        valid = False
    client = svc.create_training_client_from_state_with_optimizer(
        paths["state"], base_model=MODEL
    ).result()
    if not (folder / "resume.json").exists():
        loss = client.forward(
            [datum(shifted(prompt, target))], "cross_entropy"
        ).result()
        print("Restored state. Fixture valid:", valid, flush=True)
        save(folder / "resume.json", {"valid": valid, "metrics": loss.metrics})
    files = backup(tinker.RestClient(), client, "qualification", folder)
    save(
        folder / "complete.json",
        {
            "valid": valid,
            "paths": paths,
            "backup_bytes": sum(f["bytes"] for f in files.values()),
        },
    )
    print("Private backup verified.", flush=True)


if __name__ == "__main__":
    main()
