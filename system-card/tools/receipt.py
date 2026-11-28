"""Run build and verify, then write build-receipt.json. usage: receipt.py"""
import datetime, hashlib, json, os, pathlib, subprocess
H = pathlib.Path(__file__).resolve().parents[1]; OUT = H.parent / "output/system-card"
PDF = OUT / "laplace-oracle-system-card-v1.0.pdf"; env = dict(os.environ)
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
def run(cmd):
    r = subprocess.run(cmd, cwd=H, env=env, capture_output=True, text=True)
    tail = [l.replace(str(H.parent), "<repo>").replace(str(pathlib.Path.home()), "~") for l in (r.stdout + r.stderr).strip().splitlines()[-6:]]
    return {"command": " ".join(cmd), "exit_code": r.returncode, "tail": tail}
def ver(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip().splitlines()
    if r.returncode != 0 or not out: raise SystemExit(f"version check failed: {' '.join(cmd)} (exit {r.returncode})")
    return out[0]
import shutil, platform
q = env.get("QUARTO", "quarto"); py = env.get("PYTHON", "python3")
qbin = pathlib.Path(shutil.which(q) or q).resolve()
arch = {"x86_64": "x86_64", "AMD64": "x86_64", "arm64": "aarch64", "aarch64": "aarch64"}[platform.machine()]
typst_bin = qbin.parent / "tools" / arch / "typst"
if not typst_bin.is_file(): raise SystemExit(f"bundled Typst not found at {typst_bin}")
pyinfo = json.loads(subprocess.run([py, "-c", "import sys, json, platform, importlib.metadata as m; print(json.dumps({'executable': sys.executable, 'version': platform.python_version(), 'packages': {d: m.version(d) for d in sys.argv[1:]}}))",
                                    *[l.split("==")[0] for l in (H / "requirements.txt").read_text().split("\n") if "==" in l]], capture_output=True, text=True, check=True).stdout)
pinned = dict(l.split("==") for l in (H / "requirements.txt").read_text().split("\n") if "==" in l)
if pinned != pyinfo["packages"]: raise SystemExit(f"installed packages differ from requirements.txt: {pyinfo['packages']}")
steps = [run(["tools/build.sh"]), run(["tools/verify.sh"])]
HTML = OUT / "laplace-oracle-system-card-v1.0.html"
info = subprocess.run(["pdfinfo", str(PDF)], capture_output=True, text=True).stdout
receipt = {
  "document": "Laplace Oracle System Card", "version": "1.0", "status": "final v1.0, staged; publication date set at launch", "publication_date": None,
  "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
  "source_revision": subprocess.run(["git", "rev-parse", "HEAD"], cwd=H, capture_output=True, text=True).stdout.strip(),
  "source_tree_state": "system-card/ not yet committed",
  "tools": {"quarto": {"version": ver([q, "--version"]), "executable": str(qbin), "sha256": sha(qbin)},
            "typst": {"version_via_quarto": ver([q, "typst", "--version"]), "version_direct": ver([str(typst_bin), "--version"]),
                      "executable": str(typst_bin), "sha256": sha(typst_bin), "bundled_with_quarto": True,
                      "override_env_QUARTO_TYPST": env.get("QUARTO_TYPST")},
            "python": {"executable": pyinfo["executable"], "version": pyinfo["version"], "packages_installed": pyinfo["packages"],
                       "packages_match_requirements": True},
            "pdftotext": subprocess.run(["pdftotext", "-v"], capture_output=True, text=True).stderr.splitlines()[0],
            "pandoc": ver([q, "pandoc", "--version"])},
  "inputs": {str(p.relative_to(H)): sha(p) for p in sorted(list((H / "data").glob("*.json")) + list((H / "assets").rglob("*.*")) +
             [H / "oracle-system-card.qmd", H / "_quarto.yml", H / "references.bib"] + list((H / "template").glob("*")) + list((H / "tools").glob("*")))},
  "steps": steps,
  "pages": int([l for l in info.splitlines() if l.startswith("Pages:")][0].split()[1]),
  "pdf_sha256": sha(PDF), "pdf_bytes": PDF.stat().st_size, "html_sha256": sha(HTML),
  "checks": {
    "numeric_inputs": "validate_inputs.py: denominators (384 IID + 452 OOD worlds, 23,408 episodes), bounds, interval nesting, token and credit accounting",
    "provenance": "check_provenance.py (when PRIVATE_DIR is set): snapshot re-derived byte-identical from 12 private source files; digests kept outside the package",
    "tables": "every generated table cell equals an independent re-derivation from the snapshot by key, and each row's label and values appear in order on one line of the PDF",
    "figures": "every plotted value recorded by build_figures.py equals the snapshot value for that arm and metric; drawn labels are formatted from those values",
    "prose": "each registered number appears inside one sentence that also names its arm, metric or panel; this does not parse sentence meaning",
    "rounding": "no alternative whole-percent rounding of a duplicate-diagnostic forecast appears",
    "negative_tests": "swapping two table cells, two PDF row values, or one prose value each makes verify_claims.py fail",
    "fonts": "all fonts embedded and subset", "metadata": "title, author, keywords; no date",
    "links": "every PDF URI annotation parsed from the file: https scheme, allowed host, no backslash or %5C escape; the site link is required on every page and the licence, repository, reference and six model links must be present",
    "relations": "22 qualitative sentences (orderings, all/only/exception claims, optimal-action calculation) recomputed from the snapshot and required verbatim in the PDF text", "html": "semantic HTML companion from the same source: alt text on every image, scope on every header cell, a row header starting every body row, no external requests. These are structural checks only",
    "disclosure": "regex scan of PDF text, data and register", "page_images": "review/pages at 100 dpi; every page inspected"},
  "optimizer_accounting": {"original_batch_optimizer_steps": {"rl-173": 40, "rl-271": 32, "rl-389": 40, "total": 112},
    "superseded_original_batches": {"rl-173": 8, "rl-389": 8}, "recovery_replay_optimizer_executions": {"rl-173": 1, "rl-389": 1, "total": 2},
    "rejected_replay_batches_before_optimizer_step": {"rl-173": "update 25", "rl-389": "update 1"}, "applied_optimizer_executions_total": 114,
    "final_lineage_batches": {"rl-173": 32, "rl-271": 32, "rl-389": 32, "total": 96},
    "sources": ["report/training-usage.json (optimizer_steps, optimizer_replay_steps)", "report/model-card.md (definitions)",
                "models/rl-173/recoveries/superseded-24-f40e587a72f3.json", "models/rl-389/recoveries/superseded-0-0b46611da1e3.json",
                "models/rl-*/recoveries/*/replayed-*.json (one replayed batch each, reduction matched)", "src/laplace_oracle/recover.py (checkpoint only after all replayed batches)"],
    "amendment_search": "retained provider/, archive/, report/ and docs/ records; only provider/storage-authorization-v2.json found (checkpoint storage)"},
  "unverified": ["Unregistered numbers in prose are not individually checked; the register lists every checked value",
                 "Sentence-level context checks show co-occurrence, not that the sentence states the relation correctly"],
  "skipped": ["PDF/UA or tagged-PDF validation: Typst 0.13 output is untagged (Tagged: no); conformance not claimed. The semantic HTML companion passes the structural checks listed above; screen-reader, keyboard, colour-contrast and WCAG conformance testing were not done, and no accessibility conformance is claimed",
              "External link reachability: offline build; GitHub and Hugging Face destinations private until release",
              "Print proof on physical paper"],
}
private = {"tools_paths": {"quarto": str(qbin), "typst": str(typst_bin), "python": pyinfo["executable"]},
           "optimizer_accounting_sources": receipt["optimizer_accounting"].pop("sources"),
           "amendment_search": receipt["optimizer_accounting"].pop("amendment_search")}
for k, rel in (("quarto", qbin.relative_to(qbin.parents[1])), ("typst", typst_bin.relative_to(qbin.parents[1]))):
    receipt["tools"][k]["executable"] = f"<quarto install>/{rel}"
receipt["tools"]["python"]["executable"] = "<venv>/bin/python"
(H / "build-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
if env.get("PRIVATE_RECEIPT_OUT"): pathlib.Path(env["PRIVATE_RECEIPT_OUT"]).write_text(json.dumps(private, indent=2) + "\n")
print("receipt", [s["exit_code"] for s in steps], receipt["pages"], receipt["pdf_sha256"][:16])
