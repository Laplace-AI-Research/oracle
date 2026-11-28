#!/usr/bin/env bash
# Verify the built card. Each step prints what it proves. Set PRIVATE_DIR to also re-derive the snapshot from private records.
set -uo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"; OUT="$HERE/../output/system-card"; PDF="$OUT/laplace-oracle-system-card-v1.0.pdf"
HTML="$OUT/laplace-oracle-system-card-v1.0.html"; PY="${PYTHON:-python3}"; rc=0; step() { echo "== $1"; }
mkdir -p "$OUT/review"
step "inputs: snapshot denominators, bounds, interval nesting and accounting are internally consistent"
"$PY" "$HERE/tools/validate_inputs.py" "$HERE/data" || rc=1
if [ -n "${PRIVATE_DIR:-}" ]; then
  step "provenance: snapshot is a byte-identical re-derivation of the private study records"
  "$PY" "$HERE/tools/check_provenance.py" "$PRIVATE_DIR" "${PRIVATE_PROVENANCE_OUT:-$OUT/review/private-provenance.json}" || rc=1
else echo "== provenance: skipped (PRIVATE_DIR not set)"; fi
pdftotext "$PDF" "$OUT/review/text-flow.txt" && pdftotext -layout "$PDF" "$OUT/review/text.txt" || rc=1
step "claims: table cells match the snapshot and appear in the right PDF row; figure data; prose numbers in context; rounding"
"$PY" "$HERE/tools/verify_claims.py" "$HERE/data" "$HERE/_generated/tables" "$HERE/_generated/figures/figure-data.json" \
  "$OUT/review/text-flow.txt" "$OUT/review/text.txt" "$HERE/claim-register.csv" || rc=1
step "fonts: every font is embedded"
pdffonts "$PDF" | tee "$OUT/review/fonts.txt" | awk 'NR>2 && $(NF-4)!="yes"{bad=1} END{exit bad}' && echo "all fonts embedded" || { echo "unembedded font"; rc=1; }
step "metadata"
pdfinfo "$PDF" | tee "$OUT/review/pdfinfo.txt" | grep -E "^(Title|Author|Keywords|Pages|Tagged):"
step "links: every PDF URI annotation has an https scheme, an allowed host, no backslash or encoded escape; required targets present"
"$PY" - "$PDF" <<'PY' || rc=1
import sys, re, pypdf
from urllib.parse import urlsplit
r = pypdf.PdfReader(sys.argv[1]); per, internal, bad = {}, 0, []
HOSTS = {"laplaceresearch.org", "github.com", "huggingface.co", "doi.org", "assets.claude.com", "creativecommons.org", "www.apache.org"}
for n, p in enumerate(r.pages, 1):
    for a in p.get("/Annots") or []:
        a = a.get_object(); act = a.get("/A")
        if act and act.get("/URI"):
            u = str(act["/URI"]); per.setdefault(u, set()).add(n); s = urlsplit(u)
            if s.scheme != "https" or s.netloc not in HOSTS or "\\" in u or re.search(r"%5C|%2F%2F", u, re.I) or not s.path: bad.append((n, u))
        elif a.get("/Dest") or (act and act.get("/D")): internal += 1
need = {"https://laplaceresearch.org/oracle/": set(range(1, len(r.pages) + 1)), "https://www.apache.org/licenses/LICENSE-2.0": None,
        "https://creativecommons.org/licenses/by/4.0/": None, "https://github.com/Laplace-AI-Research/oracle": None,
        "https://assets.claude.com/27d60918d218125e7504bc7354c4b4626ec56b11.pdf": None,
        **{f"https://huggingface.co/Laplace-AI-Research/Oracle-{m}": None for m in ("Lyra", "Vega", "Aquila", "Altair", "Cygnus", "Deneb")}}
missing = [u for u, pages in need.items() if u not in per or (pages and not pages <= per[u])]
print(f"outline entries: {len(r.outline)}; internal links: {internal}; distinct external URIs: {len(per)}; invalid: {len(bad)}; missing required: {len(missing)}")
print("  site link on pages:", sorted(per.get("https://laplaceresearch.org/oracle/", [])))
for x in bad + missing: print("  PROBLEM", x)
assert len(r.outline) >= 10 and internal >= 30 and not bad and not missing
PY
step "html companion: images have alt text, header cells carry scope, every body row starts with a row header, no external requests"
"$PY" - "$HTML" <<'PY' || rc=1
import sys, re
from html.parser import HTMLParser
class P(HTMLParser):
    def __init__(s): super().__init__(); s.img = s.noalt = s.tables = s.th = s.unscoped = s.rows_without_header = 0; s.ext = []; s.inbody = False; s.first = None
    def handle_starttag(s, t, a):
        a = dict(a)
        if t == "img": s.img += 1; s.noalt += not a.get("alt")
        if t == "table": s.tables += 1
        if t == "th": s.th += 1; s.unscoped += "scope" not in a
        if t == "tbody": s.inbody = True
        if t == "tr" and s.inbody: s.first = "pending"
        if t in ("td", "th") and s.first == "pending": s.first = None; s.rows_without_header += t == "td"
        if t in ("script", "link", "img") and re.match(r"https?://", a.get("src") or a.get("href") or ""): s.ext.append(a.get("src") or a.get("href"))
p = P(); p.feed(open(sys.argv[1]).read())
print(f"images {p.img}, without alt {p.noalt}; tables {p.tables}, header cells {p.th}, without scope {p.unscoped}; body rows without a row header {p.rows_without_header}; external requests {len(p.ext)}")
assert p.noalt == 0 and p.th >= p.tables and not p.ext and p.unscoped == 0 and p.rows_without_header == 0
PY
step "release state: no draft, review or not-for-publication wording in PDF text, PDF metadata, HTML or output file names"
if grep -n -i -E "draft|for review|not for publication|private review" "$OUT/review/text-flow.txt" "$OUT/review/pdfinfo.txt" <(python3 -c "import re,sys,html;print(html.unescape(re.sub(r'<[^>]+>',' ',open(sys.argv[1]).read())))" "$HTML") <(ls "$OUT"); then echo "draft wording found"; rc=1; else echo "no draft wording in release files"; fi
step "disclosure: no private paths, handles, signed URLs, credentials or billing terms in PDF text, data or register"
if grep -niE "tinker://|sampler_weights|/Users/|/home/|api[_-]?key|token=|X-Amz|X-Goog|\\\$[0-9]+\\.[0-9]{2}|billing|invoice" "$OUT/review/text-flow.txt" "$HERE"/data/*.json "$HERE/claim-register.csv"; then echo "disclosure scan hit"; rc=1; else echo "disclosure scan clean"; fi
step "pages: every page rendered at 100 dpi for visual inspection"
rm -rf "$OUT/review/pages"; mkdir -p "$OUT/review/pages"; pdftoppm -r 100 -png "$PDF" "$OUT/review/pages/page" && ls "$OUT/review/pages" | wc -l
step "hash"; sha256sum "$PDF" "$HTML"
exit $rc
