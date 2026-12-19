#!/usr/bin/env python3
"""Measure a lab's behaviour headlessly, to verify the numbers a page claims.

usage: python3 tools/probe.py SLUG "ANCHOR" 'JS body that returns a JSON-able value'
Copies the page to a temporary file next to it, injects the JS right after the LAST occurrence
of ANCHOR (usually the final init call, e.g. "init(); draw();"), runs headless Chrome and
prints the returned value as JSON. The JS sees all page-level variables (ui, functions, state).
Example: python3 tools/probe.py muon "init(); draw();" 'for(let i=0;i<300;i++) stepAll(); return hist.at(-1);'"""
import os, re, subprocess, sys, tempfile
import atlas
CHROME = next((c for c in ["google-chrome", "chromium", "chromium-browser"] if subprocess.run(["which", c], capture_output=True).returncode == 0), None)
slug, anchor, js = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(atlas.page(slug), encoding="utf-8").read()
assert anchor in s, "anchor not found in page"
i = s.rfind(anchor) + len(anchor)
inj = '\nsetTimeout(()=>{ try { const __o=(()=>{' + js + '})(); console.log("PRB:"+JSON.stringify(__o)); } catch(e) { console.log("PRB:ERR "+e.message+" "+e.stack); } },10);'
fd, path = tempfile.mkstemp(prefix=f"_probe_{slug}_", suffix=".html", dir=atlas.folder(slug))
os.write(fd, (s[:i] + inj + s[i:]).encode()); os.close(fd)
try:
    with tempfile.TemporaryDirectory() as prof:
        r = subprocess.run(["timeout", "500", CHROME, "--headless=new", "--disable-gpu", "--no-sandbox", f"--user-data-dir={prof}",
                            "--enable-logging=stderr", "--v=0", "--virtual-time-budget=4000", "--dump-dom", "file://" + path],
                           capture_output=True, text=True)
    m = re.findall(r'PRB:(.*?)", source', r.stderr)
    print(m[0][:4000] if m else "NO OUTPUT\n" + r.stderr[-1500:])
finally:
    os.remove(path)
