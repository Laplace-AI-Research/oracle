"""Fixed-history controls and a fresh interactive example for every delivered model."""

import json

from .archive import inventory
from .controls import evaluate_controls
from .demo import play_demo
from .diagnostics import fixtures
from .hosted import service
from .learning import Renderer
from .panels import HOME, save


def run():
    renderer = Renderer()
    folder = HOME / "diagnostics"
    with service("learned-fixed-histories") as svc:
        for item in inventory():
            arm = item["name"]
            client = svc.create_sampling_client(
                model_path=item["hosted"]["sampler"]
            ).result()
            fixtures(client, renderer, arm, folder)
            evaluate_controls(client, renderer, arm, folder / "information")
            example = folder / "examples" / arm
            if not (example / "scoring.json").exists():
                public, score = play_demo(arm, 0, 4)
                save(example / "episode.json", public)
                save(
                    example / "scoring.json",
                    json.loads(json.dumps(score, default=float)),
                )
            print("Verified model diagnostics", arm, flush=True)


if __name__ == "__main__":
    run()
