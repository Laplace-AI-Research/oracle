"""Add header scope to the HTML companion's tables: column headers get scope=col, the first cell of each body row becomes a row header.
usage: html_a11y.py FILE"""
import re, sys
p = sys.argv[1]; h = open(p).read()
def table(m):
    t = m.group(0)
    t = re.sub(r"<th(?![^>]*scope)", '<th scope="col"', t.split("<tbody")[0]) + ("<tbody" + t.split("<tbody", 1)[1] if "<tbody" in t else "")
    def body(b):
        return re.sub(r"(<tr[^>]*>\s*)<td([^>]*)>(.*?)</td>", lambda r: f'{r.group(1)}<th scope="row"{r.group(2)}>{r.group(3)}</th>', b.group(0), flags=re.S)
    return re.sub(r"<tbody.*?</tbody>", body, t, flags=re.S)
h, n = re.subn(r"<table.*?</table>", table, h, flags=re.S)
open(p, "w").write(h); print(f"html tables with header scope: {n}")
