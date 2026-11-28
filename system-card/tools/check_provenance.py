"""Re-derive the public snapshot from the private study records and confirm it is byte-identical.
Run only where the private records exist. usage: check_provenance.py PRIVATE_EXPERIMENT_DIR PRIVATE_OUT_JSON
Writes the private source digests to PRIVATE_OUT_JSON, which stays outside the public package."""
import hashlib, json, pathlib, subprocess, sys, tempfile
H = pathlib.Path(__file__).resolve().parents[1]; PRIV, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
with tempfile.TemporaryDirectory() as t:
    subprocess.run([sys.executable, str(H / "tools/make_snapshot.py"), str(PRIV), t], check=True, capture_output=True)
    same = {f: (pathlib.Path(t) / f).read_bytes() == (H / "data" / f).read_bytes() for f in ("results-public.json", "diagnostic-public.json")}
srcs = ["design.json", "evaluation-freeze.json", "report/scorecard.json", "report/training-usage.json", "report/adapter-audit.json"] + \
       sorted(str(p.relative_to(PRIV)) for p in (PRIV / "diagnostics").glob("*-summary.json"))
rec = {"snapshot_rederived_identical": same, "private_sources_sha256": {s: sha(PRIV / s) for s in srcs},
       "snapshot_sha256": {f: sha(H / "data" / f) for f in same}}
OUT.write_text(json.dumps(rec, indent=1) + "\n")
if not all(same.values()): sys.exit(f"snapshot differs from private re-derivation: {same}")
print(f"provenance ok: snapshot re-derived byte-identical from {len(srcs)} private source files")
