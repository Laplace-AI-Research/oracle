"""Fresh-snapshot policy gradient with leave-one-out returns on paired worlds."""

import json
import secrets
from collections import Counter
from statistics import mean

from .benchmark import BUDGETS
from .hosted import checkpoint, service, storage, update
from .learning import MODEL, Renderer, leave_one_out, shifted
from .panels import HOME, load_panel, save
from .rollout import Task, panel


def gradient_batch(rows, batch, name, episodes):
    positions = []
    zeros = 0
    for i, case in enumerate(batch):
        group = rows[4 * i : 4 * i + 4]
        if len(group) != 4 or any(
            row["uid"] != case.uid or row["arm"] != name or row["draw"] != k
            for k, row in enumerate(group)
        ):
            raise ValueError("mixed world or sampling snapshot")
        advantages = leave_one_out([row["reward"] for row in group])
        zeros += int(all(a == 0 for a in advantages))
        for row, advantage in zip(group, advantages, strict=True):
            if advantage == 0:
                continue
            for turn in row["turns"]:
                p = episodes / row["key"] / f"step-{turn['step']}.json"
                seg = json.loads(p.read_bytes())
                positions.append(
                    shifted(
                        seg["prompt"],
                        seg["ids"],
                        advantage=advantage / 64,
                        behavior=seg["logprobs"],
                    )
                )
    return positions, zeros


def learn(selected: dict, *, through: int = 32) -> dict:
    if through not in (8, 16, 24, 32):
        raise ValueError("restore boundaries are every eight batches")
    seed = selected["seed"]
    folder = HOME / "models" / f"rl-{seed}"
    final = folder / "final.json"
    if final.exists():
        return json.loads(final.read_bytes())
    markers = sorted(folder.glob("completed-*.json"))
    start = json.loads(markers[-1].read_bytes()) if markers else None
    begin = start["updates"] if start else 0
    if begin >= through:
        recovered = json.loads((folder / f"completed-{through:02}.json").read_bytes())
        if through == 32:
            save(final, recovered)
        return recovered
    storage()
    from .recover import pending_block, recover

    while original := pending_block(folder, begin):
        start = recover(seed, original, execute=True)
        begin = start["updates"]
        if begin == through:
            return start
    cases = load_panel("rl")
    renderer = Renderer()
    attempt = secrets.token_hex(6)
    log = folder / "attempts" / attempt
    with service(f"rl-{seed}") as svc:
        if start:
            client = svc.create_training_client_from_state_with_optimizer(
                start["state"], base_model=MODEL
            ).result()
        else:
            client = svc.create_training_client_from_state(
                selected["state"], base_model=MODEL
            ).result()
        for index in range(begin, through):
            batch = cases[index * 16 : (index + 1) * 16]
            name = f"rl-{seed}-{attempt}-update-{index}"
            sampler = client.save_weights_and_get_sampling_client().result()
            tasks = [
                Task(case, BUDGETS[(index + i) % 4], k)
                for i, case in enumerate(batch)
                for k in range(4)
            ]
            rows = panel(sampler, renderer, name, tasks, log / "episodes", 1.0)
            positions, zeros = gradient_batch(rows, batch, name, log / "episodes")
            save(
                log / f"intent-{index}.json",
                dict(snapshot=name, episodes=[r["key"] for r in rows]),
            )
            metrics = (
                update(client, positions, 3e-5, "importance_sampling")
                if positions
                else {}
            )
            summary = dict(
                index=index,
                zero_groups=zeros,
                n=len(rows),
                metrics=metrics,
                reasons=dict(Counter(r["reason"] for r in rows)),
                reward=mean(r["reward"] for r in rows),
                tokens=sum(r["tokens"] for r in rows),
            )
            save(log / f"updated-{index}.json", summary)
            print(
                name,
                "mean reward",
                round(summary["reward"], 4),
                "zero groups",
                zeros,
                flush=True,
            )
            if (index + 1) % 8 == 0:
                paths = checkpoint(client, f"rl-{seed}-u{index + 1}", log)
                item = dict(
                    **paths,
                    updates=index + 1,
                    seed=seed,
                    attempt=attempt,
                    name=f"rl-{seed}-u{index + 1}",
                    parent=selected["sampler"],
                )
                save(folder / f"completed-{index + 1:02}.json", item)
        result = json.loads((folder / f"completed-{through:02}.json").read_bytes())
        if through == 32:
            save(final, result)
    return result
