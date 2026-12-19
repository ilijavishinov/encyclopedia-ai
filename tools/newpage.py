#!/usr/bin/env python3
"""Create topic pages from a compact source on stdin (or files given as arguments).

@@page <slug>
cat: numeric
year: 1985
title: Page title
who: People (year)
paper: Key paper (year)
blurb: One-line summary for cards and the timeline.
item: Checklist item name          (optional, repeatable: tags tools/checklist.txt with the slug)
libs: nn tree                      (optional extra assets/*.js)
css: .x{...}                       (optional page-specific CSS)
noterms: rank, margin              (optional: glossary terms this page uses in another sense, no tooltip)
@@lesson
...lesson HTML (intuition, how, history, $$formulas$$ + .fx, try, refs)...
@@lab                               (optional; default = one canvas #c + legend #leg + controls #ctl + readout #ro)
...aside HTML...
@@script
...lab JavaScript...
@@end

For each page it writes topics/<area folder>/<slug>/index.html (overwriting), registers the topic in
assets/topics.js (unless the slug exists), tags checklist items, checks the lesson
structure, and finally rebuilds checklist.html.
Links to other topics: write href="slug.html"; they are turned into the right relative path."""
import fcntl, json, os, re, subprocess, sys
import atlas
from atlas import ROOT

DEFAULT_LAB = '''  <div class="viz"><canvas id="c"></canvas><div id="leg"></div></div>
  <div class="controls" id="ctl"></div>
  <div id="ro"></div>'''


def parse(text):
    """Sections @@lesson / @@lab / @@script may come in any order after the metadata lines."""
    pages = []
    for chunk in re.split(r"^@@page\s+", text, flags=re.M)[1:]:
        slug, rest = chunk.split("\n", 1)
        rest = rest.split("\n@@end", 1)[0]
        parts = re.split(r"^@@(lesson|lab|script)[ \t]*\n", rest, flags=re.M)
        head, sec = parts[0], dict(zip(parts[1::2], parts[2::2]))
        meta = {"item": []}
        for line in head.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                k, v = k.strip(), v.strip()
                if k == "item": meta["item"].append(v)
                else: meta[k] = v
        assert "lesson" in sec and "script" in sec, f"{slug}: needs @@lesson and @@script sections"
        pages.append(dict(slug=slug.strip(), lesson=sec["lesson"].rstrip(), lab=sec.get("lab"), script=sec["script"].rstrip(), **meta))
    return pages


def write_page(p):
    libs = "".join(f'<script src="../../../assets/{l}.js"></script>\n' for l in p.get("libs", "").split())
    css = f"<style>{p['css']}</style>\n" if p.get("css") else ""
    noterms = ' data-noterms="%s"' % p["noterms"].replace('"', "&quot;") if p.get("noterms") else ""
    title = p["title"].replace("&", "&amp;").replace("<", "&lt;")
    html = f'''<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="stylesheet" href="../../../assets/vendor/katex/katex.min.css">
<link rel="stylesheet" href="../../../assets/style.css">
<script defer src="../../../assets/vendor/katex/katex.min.js"></script>
<script defer src="../../../assets/vendor/katex/auto-render.min.js"></script>
<script src="../../../assets/topics.js"></script>
<script src="../../../assets/lib.js"></script>
{libs}{css}</head>
<body data-topic="{p['slug']}"{noterms}>
<div class="layout">
<article class="lesson">
{p['lesson']}
</article>
<aside class="lab">
{(p['lab'] or DEFAULT_LAB).rstrip()}
</aside>
</div>
<script>
{p['script']}
</script>
</body></html>
'''
    known = atlas.topics()
    def to(m):
        if m.group(1) in known: return f'href="{atlas.link(m.group(1))}"'
        print(f"  WARN {p['slug']}: link to {m.group(1)}, which is not a page yet"); return m.group(0)
    html = re.sub(r'href="([a-z0-9-]+)\.html"', to, html)
    path = atlas.page(p["slug"], p["cat"])
    if known.get(p["slug"], p["cat"]) != p["cat"]: print(f"  NOTE {p['slug']} stays in area {known[p['slug']]!r}, where it is registered")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w", encoding="utf-8").write(html)


def register(p):
    path = os.path.join(ROOT, "assets", "topics.js")
    s = open(path, encoding="utf-8").read()
    if re.search(r'slug: "%s"' % re.escape(p["slug"]), s):
        return False
    cats = re.findall(r"^  (\w+):\s*\{ name", s, re.M)
    assert p["cat"] in cats, f"unknown cat {p['cat']}"
    j = lambda x: json.dumps(x, ensure_ascii=False)
    entry = (f'  {{ slug: {j(p["slug"])}, cat: {j(p["cat"])}, year: {int(p["year"])}, title: {j(p["title"])},\n'
             f'    who: {j(p["who"])}, paper: {j(p["paper"])},\n    blurb: {j(p["blurb"])} }},\n')
    end = s.index("];", s.index("window.TOPICS"))
    open(path + ".new", "w", encoding="utf-8").write(s[:end] + entry + s[end:]); os.replace(path + ".new", path)
    return True


def tag_items(p):
    path = os.path.join(ROOT, "tools", "checklist.txt")
    lines = open(path, encoding="utf-8").read().split("\n")
    for name in p["item"]:
        hit = False
        for i, line in enumerate(lines):
            parts = [x.strip() for x in line.split("|")]
            if line.startswith("## ") or parts[0] != name: continue
            parts = (parts + ["", ""])[:3]; parts[2] = p["slug"]
            lines[i] = " | ".join(parts); hit = True
        if not hit: print(f"  WARN checklist item not found: {name!r}")
    open(path, "w", encoding="utf-8").write("\n".join(lines))


def check(p):
    les, probs = p["lesson"], []
    n_disp = len(re.findall(r"\$\$.*?\$\$", les, re.S))
    for need, msg in [('class="intuition"', "intuition"), ('class="how"', "how-steps"), ("callout try", "try"), ('class="refs"', "refs")]:
        if need not in les: probs.append("no " + msg)
    if les.count('class="fx"') < n_disp: probs.append(f"fx {les.count('class=\"fx\"')} < {n_disp} formulas")
    return probs


def main():
    text = "".join(open(f, encoding="utf-8").read() for f in sys.argv[1:]) if sys.argv[1:] else sys.stdin.read()
    # shared files (topics.js, checklist.txt, checklist.html) are edited under an exclusive lock,
    # so several authors (or agents) can run this tool at the same time
    with open(os.path.join(ROOT, "tools", ".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        for p in parse(text):
            ts = open(os.path.join(ROOT, "assets", "topics.js"), encoding="utf-8").read()
            m = re.search(r'slug: "%s", cat: "\w+", year: -?\d+, title: (".*?"),' % re.escape(p["slug"]), ts)
            if m and json.loads(m.group(1)) != p["title"]:
                print(f"{p['slug']}: REFUSED - slug already used by another page titled {m.group(1)}; pick a different slug")
                continue
            new = register(p)
            write_page(p)
            tag_items(p)
            probs = check(p)
            print(f"{p['slug']}: written{', registered' if new else ''}{'; PROBLEMS: ' + ', '.join(probs) if probs else ''}")
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "build_checklist.py")], check=True)


if __name__ == "__main__":
    main()
