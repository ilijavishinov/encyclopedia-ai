#!/usr/bin/env python3
"""Smoke-test every page in headless Chrome: report JS console errors and save screenshots.

usage: python3 tools/smoke_test.py [slug | index | glossary | checklist ...] [--shots DIR] [--autoplay] [--jobs N]
  --autoplay  open pages with #autoplay so every ▶ button starts running (exercises training loops)
  --jobs N    pages tested side by side, each in its own Chrome profile (default 3; output order is unchanged)
"""
import os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import atlas
from atlas import ROOT

TOP = {"index": "index.html", "glossary": "glossary.html", "checklist": "checklist.html"}
CHROME = next((c for c in ["google-chrome", "chromium", "chromium-browser"] if subprocess.run(["which", c], capture_output=True).returncode == 0), None)


def missing_files(path):
    """Local files the page refers to (links, scripts, styles, its figure) that do not exist."""
    html, here = open(path, encoding="utf-8").read(), os.path.dirname(path)
    refs = re.findall(r'\b(?:href|src)="([^"#$]+)"', html)
    if os.path.exists(os.path.join(here, "python.js")): refs.append("figure.webp")
    return [f"missing file: {r}" for r in refs if not re.match(r"[a-z]+:", r) and not os.path.exists(os.path.join(here, r.split("#")[0].split("?")[0]))]


def broken_formulas(path):
    """Formulas with a bare "<" before a letter: the browser reads it as an HTML tag and drops text. Write &lt; instead."""
    html = re.sub(r"<script\b.*?</script>|<style\b.*?</style>|<!--.*?-->", "", open(path, encoding="utf-8").read(), flags=re.S)
    tag = re.compile(r"</?(?:b|i|em|strong|span|code|li|p|div|td|th|tr|ul|ol|a|h\d|br|label|sub|sup|table|option)\b[^<]*>")
    return [f"unescaped < in a formula (write &lt;): {f[max(0, m.start() - 20):m.start() + 30]!r}"
            for a, b in re.findall(r"\$\$(.+?)\$\$|\$([^$\n]+?)\$", html, flags=re.S) for f in [a or b]
            for m in re.finditer(r"<(?=[A-Za-z/!?])", f) if not tag.match(f, m.start())]


def run(path, shot=None, width=1400, height=1100, autoplay=False):
    url = "file://" + path + ("#autoplay" if autoplay else "")
    with tempfile.TemporaryDirectory() as prof:
        args = [CHROME, "--headless=new", "--disable-gpu", "--no-sandbox", f"--user-data-dir={prof}",
                "--enable-logging=stderr", "--v=0", f"--window-size={width},{height}",
                f"--virtual-time-budget={12000 if autoplay else 4000}", "--hide-scrollbars"]
        args += [f"--screenshot={shot}"] if shot else ["--dump-dom"]
        try:
            p = subprocess.run(args + [url], capture_output=True, text=True, timeout=90)
        except subprocess.TimeoutExpired:
            return ["TIMEOUT: page did not finish within 90 s"]
    errs = [l for l in p.stderr.splitlines() if "CONSOLE" in l and ("Error" in l or "error" in l or "Uncaught" in l)]
    return errs


def main():
    argv, known = sys.argv[1:], atlas.topics()
    shots = None
    autoplay = "--autoplay" in argv
    if autoplay: argv.remove("--autoplay")
    if "--shots" in argv:
        i = argv.index("--shots"); shots = argv[i + 1]; del argv[i:i + 2]
        os.makedirs(shots, exist_ok=True)
    jobs = 3
    if "--jobs" in argv:
        i = argv.index("--jobs"); jobs = max(1, int(argv[i + 1])); del argv[i:i + 2]
    targets = argv or [*TOP, *known]
    bad = 0

    def check(s):
        path = os.path.join(ROOT, TOP[s]) if s in TOP else atlas.page(s) if s in known else ""
        if not os.path.exists(path):
            return None
        return missing_files(path) + broken_formulas(path) + run(path, os.path.join(shots, s + ".png") if shots else None, autoplay=autoplay)

    with ThreadPoolExecutor(jobs) as pool:
        for s, errs in zip(targets, pool.map(check, targets)):
            if errs is None:
                print(f"MISSING  {s}", flush=True); bad += 1; continue
            print(("FAIL " if errs else "ok   ") + s, flush=True)
            for e in errs:
                print("      ", e[:400]); bad += 1
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
