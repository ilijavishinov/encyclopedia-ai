"""Data cleaning: repair errors by their cause instead of deleting everything unusual.

400 simulated patients get typical table errors: wrong units, a code for "missing", lost decimal
points, sloppy spellings and duplicates. Because the truth is known, every rule can be judged.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CODE_IS_MISSING = True     # 999 means "not measured"
FIX_UNITS = True           # height below 100: inches -> cm
FIX_DECIMALS = True        # weight above 300: divide by 10
FIX_SPELLING = True        # trim, lower case, repair typos
REMOVE_DUPLICATES = True   # keep the first row of every name
DELETE_BEYOND = None       # delete points further from the line than this many SDs, e.g. 3
DIRT = 1.0                 # how dirty the table is, 0 to 2
SEED = 13

CITIES = ["Amsterdam", "Rotterdam", "Utrecht", "Eindhoven"]
rng = np.random.default_rng(SEED)


def sloppy(text, typos):
    """The same word as a tired person would type it."""
    kind = rng.random()
    if typos and kind < 0.15:
        i = rng.integers(2, len(text) - 1)
        return text[:i] + text[i + 1:]
    return text.lower() if kind < 0.6 else text + " "


def make_table(n=400):
    """Each row holds the true values and what the table says."""
    table = []
    for i in range(n):
        height = rng.normal(172, 9.5)
        weight = 75 + 0.95 * (height - 172) + rng.normal(0, 9)
        if rng.random() < 0.03:
            weight += rng.uniform(40, 70)                    # really very heavy: not an error
        name, city = f"Patient {i:03d}", CITIES[rng.integers(4)]
        row = {"true_h": height, "true_w": weight, "h": height, "w": weight, "name": name, "city": city, "copy": False}
        if rng.random() < 0.12 * DIRT:
            row["h"] = height / 2.54                         # typed in inches
        kind = rng.random()
        if kind < 0.05 * DIRT:
            row["w"] = 999                                   # "not measured"
        elif kind < 0.08 * DIRT:
            row["w"] = 10 * weight                           # lost decimal point
        if rng.random() < 0.3 * DIRT:
            row["city"] = sloppy(city, typos=True)
        table.append(row)
        if rng.random() < (0.45 if weight > 90 else 0.05) * DIRT:     # heavy patients come more often
            table.append({**row, "copy": True, "name": sloppy(name, typos=False) if rng.random() < 0.5 else name})
    return table


def edit_distance(a, b):
    """Levenshtein distance: the smallest number of typed letters between two words."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def tidy_city(text):
    nearest = min(CITIES, key=lambda c: edit_distance(text.strip().lower(), c.lower()))
    return nearest if edit_distance(text.strip().lower(), nearest.lower()) <= 2 else text


def summary(h, w):
    slope = np.cov(h, w, bias=True)[0, 1] / np.var(h)
    return {"average weight": np.mean(w), "SD of the weight": np.std(w), "kg per cm": slope}


def clean(table):
    """The chosen rules in a fixed order: codes, units, spelling, duplicates, deletion."""
    rows = [dict(r) for r in table if not (CODE_IS_MISSING and r["w"] == 999)]
    for r in rows:
        if FIX_UNITS and r["h"] < 100:
            r["h"] *= 2.54
        if FIX_DECIMALS and r["w"] > 300:
            r["w"] /= 10
        if FIX_SPELLING:
            r["name"], r["city"] = r["name"].strip().lower(), tidy_city(r["city"])
    if REMOVE_DUPLICATES:
        first = {}
        for r in rows:
            first.setdefault(r["name"], r)
        rows = list(first.values())
    deleted = []
    if DELETE_BEYOND is not None:
        h, w = np.array([r["h"] for r in rows]), np.array([r["w"] for r in rows])
        residual = w - w.mean() - summary(h, w)["kg per cm"] * (h - h.mean())
        far = abs(residual) > DELETE_BEYOND * residual.std()
        rows, deleted = [r for r, f in zip(rows, far) if not f], [r for r, f in zip(rows, far) if f]
    return rows, deleted


def is_wrong(r):
    return abs(r["h"] - r["true_h"]) > 0.5 or abs(r["w"] - r["true_w"]) > 0.5


def statistics(rows, h="h", w="w"):
    return summary(np.array([r[h] for r in rows]), np.array([r[w] for r in rows]))


# --- compute ------------------------------------------------------------
table = make_table()
cleaned, deleted = clean(table)
truth = statistics([r for r in table if not r["copy"]], "true_h", "true_w")
raw, now = statistics(table), statistics(cleaned)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["raw", "clean"], ["error", "error"]], figsize=(10, 6.5), height_ratios=[2.4, 1],
                             layout="constrained", sharey=False)
for key, rows, title in [("raw", table, "raw table"), ("clean", cleaned, "after the chosen repairs")]:
    for test, color, label in [(lambda r: not is_wrong(r) and not r["copy"], "C0", "correct"),
                               (lambda r: not is_wrong(r) and r["copy"], "C3", "second copy"), (is_wrong, "C7", "wrong value")]:
        part = [r for r in rows if test(r)]
        ax[key].scatter([r["h"] for r in part], [r["w"] for r in part], s=12, alpha=0.7, color=color, label=label)
    ax[key].set(title=title, xlabel="height in the table", yscale="log", xlim=(50, 210), ylim=(35, 1700))
ax["clean"].scatter([r["h"] for r in deleted], [r["w"] for r in deleted], marker="x", color="k", label="deleted")
ax["raw"].set_ylabel("weight in the table")
ax["raw"].legend(loc="center left")

for i, name in enumerate(truth):
    before, after = [max(abs(s[name] / truth[name] - 1) * 100, 0.05) for s in (raw, now)]
    ax["error"].plot([before, after], [i, i], color="0.7", zorder=1)
    ax["error"].scatter(before, i, color="C7", s=50, label="raw" if i == 0 else None)
    ax["error"].scatter(after, i, color="C6", s=50, label="cleaned" if i == 0 else None)
ax["error"].set(xscale="log", xlabel="error in % of the true value", ylim=(2.6, -0.6))
ax["error"].set_yticks(range(3), list(truth))
ax["error"].legend(loc="lower right")

print(f"{'':<18}{'raw':>9}{'cleaned':>9}{'truth':>9}")
for name in truth:
    print(f"{name:<18}{raw[name]:>9.2f}{now[name]:>9.2f}{truth[name]:>9.2f}")
for label, count in [("rows", len), ("wrong values", lambda t: sum(map(is_wrong, t))),
                     ("second copies", lambda t: sum(r["copy"] for r in t)),
                     ("different cities", lambda t: len({r["city"] for r in t}))]:
    print(f"{label:<18}{count(table):>9}{count(cleaned):>9}")
print(f"correct rows deleted by the SD rule: {sum(not is_wrong(r) and not r['copy'] for r in deleted)}")
plt.show()
