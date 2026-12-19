#!/usr/bin/env python3
"""Run the Python companion scripts and publish them on their pages.

usage: .venv/bin/python tools/build_python.py slug [slug ...]   (or --all)
       .venv/bin/python tools/build_python.py --stale             (only LISTS scripts newer than their published output)
       .venv/bin/python tools/build_python.py --stale --publish   (publishes them, whoever wrote them)
       .venv/bin/python tools/build_python.py --try slug 'LAG=5' 'PROCESS="MA(1)"; N=100' ...
           checks the knobs: runs the script once per argument with those top-level variables
           changed and prints its output (nothing is published; --out DIR keeps the figures)

       .venv/bin/python tools/build_python.py --grid OUT.png slug ...   (published figures side by side, to look at)

For each topics/<area folder>/<slug>/<slug>.py it runs the script (it must succeed within 60 s and
draw one figure), then writes figure.webp and python.js (highlighted code + printed output) into the
same folder, and refreshes the list in assets/python.js.
A script that fails is reported and is NOT published.

setup: uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt pillow
"""
import fcntl, html, io, json, keyword, os, re, subprocess, sys, tempfile, time, tokenize
from concurrent.futures import ThreadPoolExecutor
import atlas
from atlas import ROOT


def at(slug, name): return os.path.join(atlas.folder(slug), name)

# Runs in a subprocess: site colours, no window, save the figure when the script is done.
RUNNER = r'''
import runpy, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({
    "axes.prop_cycle": plt.cycler(color=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]),
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.grid": True,
    "axes.axisbelow": True, "grid.color": "#e7e7e7", "axes.titlesize": 11, "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "legend.frameon": False, "image.cmap": "Blues"})
plt.show = lambda *a, **k: None
runpy.run_path(sys.argv[1], run_name="__main__")
n = len(plt.get_fignums())
if n != 1: sys.exit(f"expected exactly 1 figure, got {n}")
plt.gcf().savefig(sys.argv[2], dpi=110, facecolor="white", pil_kwargs={"quality": 82, "method": 6})
'''


def highlight(code):
    """Python source -> HTML with <i class=k|s|c|n> for keywords, strings, comments, numbers."""
    starts = [0]
    for line in code.splitlines(keepends=True): starts.append(starts[-1] + len(line))
    out, pos, depth = [], 0, 0
    for t in tokenize.generate_tokens(io.StringIO(code).readline):
        kind = tokenize.tok_name[t.type]
        cls = ("c" if kind == "COMMENT" else "n" if kind == "NUMBER" else "s" if kind == "STRING" or kind.startswith("FSTRING_")
               else "k" if kind == "NAME" and keyword.iskeyword(t.string) else None)
        a, b = starts[t.start[0] - 1] + t.start[1], starts[min(t.end[0], len(starts)) - 1] + t.end[1]
        if not cls or b <= a or a < pos: continue
        out += [html.escape(code[pos:a], quote=False), f'<i class="{cls}">{html.escape(code[a:b], quote=False)}</i>']
        pos = b
    return "".join(out) + html.escape(code[pos:], quote=False)


def execute(src, fig):
    """Run one script; returns (stdout, error)."""
    try:
        p = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", "-c", RUNNER, src, fig], capture_output=True, text=True,
                           timeout=60, env={**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"})
    except subprocess.TimeoutExpired:
        return "", "took longer than 60 s"
    if p.returncode: return p.stdout, p.stderr.strip()[-1500:]
    return p.stdout, "" if p.stdout.strip() else "prints nothing (print the page's main readouts)"


def try_knobs(slug, settings, keep=None):
    code = open(atlas.script(slug), encoding="utf-8").read()
    with tempfile.TemporaryDirectory() as tmp:
        def one(job):
            i, setting = job
            changed = code
            for part in filter(None, (x.strip() for x in setting.split(";"))):
                name, value = (x.strip() for x in part.split("=", 1))
                changed, n = re.subn(rf"^{re.escape(name)} = .*$", lambda _: f"{name} = {value}", changed, count=1, flags=re.M)
                if not n: return setting, "", f"no top-level variable {name}"
            src = os.path.join(tmp, f"{i}.py"); open(src, "w", encoding="utf-8").write(changed)
            return setting, *execute(src, os.path.join(keep or tmp, f"{slug}-{i}.webp"))
        bad = 0
        with ThreadPoolExecutor(3) as pool:
            for setting, out, err in pool.map(one, enumerate(settings, 1)):
                bad += bool(err)
                print(f"--- {slug} with {setting}: {'FAILED ' + err if err else 'ok'}\n{out.rstrip()}", flush=True)
    sys.exit(bad > 0)


def grid(out, slugs, w=720, cols=3):
    from PIL import Image
    ims = [Image.open(at(s, "figure.webp")).convert("RGB") for s in slugs]
    ims = [i.resize((w, round(i.height * w / i.width))) for i in ims]
    rows = [ims[i:i + cols] for i in range(0, len(ims), cols)]
    sheet = Image.new("RGB", (cols * (w + 12), sum(max(i.height for i in r) + 12 for r in rows)), "#888888")
    y = 0
    for r in rows:
        for c, im in enumerate(r): sheet.paste(im, (c * (w + 12), y))
        y += max(i.height for i in r) + 12
    sheet.save(out)
    print(out, sheet.size, "order:", " ".join(slugs))


def build(slug):
    if slug not in atlas.topics(): return slug, "no such page (create it first with tools/newpage.py)"
    src = atlas.script(slug)
    if not os.path.exists(src): return slug, "MISSING " + os.path.relpath(src, ROOT)
    code = open(src, encoding="utf-8").read()
    fig, tmp = at(slug, "figure.webp"), at(slug, f".figure.{os.getpid()}.webp")
    t0 = time.time()
    out, err = execute(src, tmp)
    if err:
        if os.path.exists(tmp): os.remove(tmp)
        return slug, err
    os.replace(tmp, fig)
    data = {"slug": slug, "code": highlight(code), "out": out.rstrip()}
    open(at(slug, "python.js"), "w", encoding="utf-8").write("L.python(" + json.dumps(data, ensure_ascii=False) + ");\n")
    warn = [f"line {i} has {len(l)} chars" for i, l in enumerate(code.splitlines(), 1) if len(l) > 130]
    return slug, f"ok {time.time() - t0:.1f}s, {len(code.splitlines())} lines, figure {os.path.getsize(fig) // 1024} KB" + ("; LONG: " + ", ".join(warn) if warn else "")


def main():
    args = sys.argv[1:]
    keep = None
    if "--out" in args: i = args.index("--out"); keep = os.path.abspath(args[i + 1]); del args[i:i + 2]; os.makedirs(keep, exist_ok=True)
    if args[:1] == ["--try"]:
        try_knobs(args[1], args[2:], keep)
    if args[:1] == ["--grid"]: return grid(args[1], args[2:])
    have = [s for s in atlas.topics() if os.path.exists(atlas.script(s))]
    if args == ["--all"]: args = have
    elif args in (["--stale"], ["--stale", "--publish"]):
        publish = len(args) == 2
        js = lambda s: at(s, "python.js")
        args = [s for s in have if not os.path.exists(js(s)) or os.path.getmtime(js(s)) < os.path.getmtime(atlas.script(s))]
        if not publish: return print("\n".join(args) or "nothing is stale")
    elif not args: sys.exit(__doc__)
    bad = 0
    with ThreadPoolExecutor(3) as pool:
        for slug, msg in pool.map(build, args):
            ok = msg.startswith("ok"); bad += not ok
            print(f"{slug}: {msg if ok else 'FAILED ' + msg}", flush=True)
    with open(os.path.join(ROOT, "tools", ".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        done = sorted(s for s in atlas.topics() if os.path.exists(at(s, "python.js")))
        open(os.path.join(ROOT, "assets", "python.js"), "w").write(
            "// Pages that have a Python companion. Generated by tools/build_python.py.\nwindow.PYTHON = " + json.dumps(done) + ";\n")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
