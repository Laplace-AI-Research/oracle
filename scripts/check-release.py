"""Check local documentation, disclosed fixtures and distribution boundaries offline."""
import json
import os
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main() -> None:
    if (ROOT / '.git').exists():
        paths = subprocess.check_output(
            ['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'],
            cwd=ROOT,
        ).decode().split('\0')
        files = [ROOT / p for p in set(paths) if p and (ROOT / p).is_file()]
    else:
        # Source archives have no index; exclude local research and runtime state.
        excluded = {'.git', '.venv', 'artifacts', '__pycache__', '.pytest_cache', '.ruff_cache'}
        files = []
        for directory, subdirs, names in os.walk(ROOT):
            subdirs[:] = [name for name in subdirs if name not in excluded]
            files.extend(Path(directory) / name for name in names)
    forbidden = re.compile(
        r'^(artifacts/|data/(?:generated|sealed)/|checkpoints/|runs/|secrets/|\.env$)'
        r'|\.(?:safetensors|pt|ckpt|pem|key)$'
    )
    for path in files:
        relative = path.relative_to(ROOT).as_posix()
        if forbidden.search(relative):
            raise ValueError(f'Private/generated file in release candidate: {relative}')
        if path.stat().st_size > 5_000_000:
            raise ValueError(f'Oversized release file: {relative}')
        if path.suffix in ('.md', '.json', '.py', '.sh', '.yml', '.toml'):
            text = path.read_text()
            if re.search(r'tinker://[0-9a-f-]{36}|/Users/[a-zA-Z0-9_-]+/|X-Amz-Signature=[0-9a-f]+|X-Goog-Signature=[0-9a-f]+', text):
                raise ValueError(f'Private handle or local path: {relative}')
        if path.suffix == '.md':
            for link in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', path.read_text()):
                if re.match(r'[a-zA-Z][a-zA-Z0-9+.-]*:', link) or link.startswith('#'):
                    continue
                target = path.parent / link.split('#')[0]
                if not target.exists():
                    raise ValueError(f'Broken local link in {relative}: {link}')
    from laplace_oracle.example import _json_scalar, records
    public, scoring = records()
    for name, actual in [('public', public), ('scoring', scoring)]:
        expected = json.loads((ROOT / 'examples' / f'{name}.json').read_text())
        if json.loads(json.dumps(actual, default=_json_scalar)) != expected:
            raise ValueError(f'Fixture drift: {name}')
    results = ROOT / 'docs' / 'results'
    provenance = json.loads((results / 'provenance.json').read_text())
    if sha256((results / 'scorecard.json').read_bytes()).hexdigest() != provenance['aggregate_scorecard_sha256']:
        raise ValueError('Aggregate scorecard checksum changed')
    policy = json.loads((ROOT / 'docs' / 'release-policy.json').read_text())
    expected = {
        'status': 'public-release', 'release_kind': 'source-report-adapters-and-dataset',
        'code_license': 'Apache-2.0', 'documentation_license': 'CC-BY-4.0',
        'included_data_license': 'CC-BY-4.0',
        'model_weights': "six Hugging Face repositories at pinned revisions; Apache-2.0 for Laplace's rights; base model terms apply",
        'sealed_instances': 'released after frozen evaluation in the Hugging Face dataset',
        'private_seed_banks': 'excluded', 'evaluation_freeze_record': 'excluded',
        'raw_model_traces': 'excluded',
        'publication': 'public at launch: this repository, the six model repositories, the dataset repository, the website release and the System Card',
    }
    if any(policy.get(key) != value for key, value in expected.items()):
        raise ValueError('Release policy changed; review distribution scope explicitly')
    for name, marker in [('LICENSE', 'Apache License'),
                         ('NOTICE', 'Laplace AI Research'),
                         ('licenses/CC-BY-4.0.txt', 'Attribution 4.0 International')]:
        if marker not in (ROOT / name).read_text():
            raise ValueError(f'Missing or unexpected license material: {name}')
    print(f'Checked {len(files)} release files, local links, fixture records and scorecard digest')


if __name__ == '__main__':
    main()
