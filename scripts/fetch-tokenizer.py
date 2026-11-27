"""Fetch and verify public pinned tokenizer assets; never call the model provider."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REVISION = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
ASSETS = {'tokenizer.json': '7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6',
 'chat_template.jinja': '53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc',
 'tokenizer_config.json': 'bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636',
 'special_tokens_map.json': 'c16f44b3594563d82743ddb0417a2be1bfe3e2000dfad2da4b8f32554593e1a0'}


def main() -> None:
    folder = ROOT / "artifacts" / "experiment-v1" / "tokenizer"
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in ASSETS.items():
        target = folder / name
        if target.exists():
            payload = target.read_bytes()
        else:
            url = f"https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/{REVISION}/{name}"
            with urlopen(url, timeout=60) as response:
                payload = response.read()
        if sha256(payload).hexdigest() != expected:
            raise ValueError(f"Pinned asset digest mismatch: {name}")
        if not target.exists():
            with target.open("xb") as output:
                output.write(payload)
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
