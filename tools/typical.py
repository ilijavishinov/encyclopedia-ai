#!/usr/bin/env python3
"""Checks that the published example of a topic script is typical, not a lucky draw.

usage: .venv/bin/python tools/typical.py slug [slug ...] [--seeds 12] [--jobs 6]      (or --all)
Runs the script with its own SEED and with other seeds, lines up the printed numbers, and lists the numbers for which
the published value lies far outside what the other seeds give. Nothing is published or changed.
"""
import glob, os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import atlas

NUM = re.compile(r"(?<![A-Za-z_\d.])[-−]?\d[\d,]*\.?\d*(?:e[-+]?\d+)?")
SEED = re.compile(r"^(SEED\s*=\s*)(\d+)", re.M)


def option(name, default):
    if name not in sys.argv: return default
    i = sys.argv.index(name); value = int(sys.argv[i + 1]); del sys.argv[i:i + 2]; return value


def output(source, seed, folder):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "run.py"); open(path, "w").write(SEED.sub(rf"\g<1>{seed}", source, count=1))
        env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        r = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=180, env=env, cwd=folder)
    return r.stdout if r.returncode == 0 else None


def numbers(text):
    """{(line with the numbers blanked, which repeat of that line, position): value}"""
    out, seen = {}, {}
    for line in text.splitlines():
        key = re.sub(r"\s+", " ", NUM.sub("#", line)).strip(); k = seen[key] = seen.get(key, 0) + 1
        for i, m in enumerate(NUM.findall(line)): out[key, k, i] = float(m.replace(",", "").replace("−", "-"))
    return out


def check(slug, pool, seeds):
    folder = atlas.folder(slug); source = open(os.path.join(folder, slug + ".py"), encoding="utf-8").read(); m = SEED.search(source)
    if not m: return None
    runs = list(pool.map(lambda s: output(source, s, folder), [int(m.group(2))] + [1000 + 7 * i for i in range(seeds)]))
    if runs[0] is None: return ["the script fails with its own seed"]
    flags = [f"fails with {sum(r is None for r in runs[1:])} of {seeds} other seeds"] if None in runs else []
    mine, others = numbers(runs[0]), [numbers(r) for r in runs[1:] if r is not None]
    for key, v in mine.items():
        w = np.array([o[key] for o in others if key in o])
        if len(w) < 6 or np.ptp(w) == 0 and w[0] == v: continue
        q1, med, q3 = np.percentile(w, [25, 50, 75]); far = abs(v - med) / max(q3 - q1, 1e-12, 0.01 * abs(med))
        if (v < w.min() or v > w.max()) and far > 2: flags.append(f"{v:g} (others {w.min():g} to {w.max():g}, middle {med:g}): {key[0][:110]}")
    return flags


if __name__ == "__main__":
    seeds, jobs = option("--seeds", 12), option("--jobs", 6); slugs = sys.argv[1:]
    if slugs == ["--all"]: slugs = [s for s in atlas.topics() if os.path.exists(os.path.join(atlas.folder(s), s + ".py"))]
    with ThreadPoolExecutor(jobs) as pool:
        for s in slugs:
            try: f = check(s, pool, seeds)
            except subprocess.TimeoutExpired: f = ["too slow to check"]
            if f is None: print(f"{s}: no SEED"); continue
            if f: print(f"{s}: {len(f)} to look at"); print(*("   " + x for x in f[:6]), sep="\n", flush=True)
