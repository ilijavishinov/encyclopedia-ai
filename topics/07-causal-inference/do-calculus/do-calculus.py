"""do-calculus & causal graphs.

Takes a causal graph, lists every path between treatment T and outcome Y, and
compares seeing (the slope in the data) with doing (the slope after cutting the
arrows into T) for every possible adjustment set.
"""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
GRAPH = "confounder"  # any key of GRAPHS
CAUSAL = 0.5          # strength of the causal arrow into Y
SIDE = 1.0            # strength of the side arrows
CUT = False           # True: do(T), cut the arrows into T
ADJUST_FOR = []       # e.g. ["Z"]

c, k = CAUSAL, SIDE
GRAPHS = {            # name: (arrows with strengths, hidden variables, node positions)
    "confounder": ({"ZT": k, "ZY": k, "TY": c}, "", {"T": (0, 0), "Y": (2, 0), "Z": (1, 1)}),
    "mediator": ({"ZT": k, "ZY": k, "TM": 0.8, "MY": 0.8, "TY": c}, "",
                 {"T": (0, 0), "Y": (2, 0), "Z": (1, 1), "M": (1, -0.6)}),
    "collider": ({"TC": k, "YC": k, "TY": c}, "", {"T": (0, 1), "Y": (2, 1), "C": (1, 0)}),
    "M-bias": ({"AT": k, "AZ": k, "BZ": k, "BY": k, "TY": c}, "AB",
               {"T": (0, 0), "Y": (2, 0), "Z": (1, 0.5), "A": (0, 1), "B": (2, 1)}),
    "butterfly": ({"AT": k, "AZ": k, "BZ": k, "BY": k, "ZT": 0.6, "ZY": 0.6, "TY": c}, "",
                  {"T": (0, 0), "Y": (2, 0), "Z": (1, 0.5), "A": (0, 1), "B": (2, 1)}),
    "front door": ({"UT": k, "UY": k, "TM": 0.9, "MY": c}, "U",
                   {"T": (0, 0), "M": (1, 0), "Y": (2, 0), "U": (1, 1)}),
}
all_arrows, hidden, position = GRAPHS[GRAPH]
cut_arrows = {a: w for a, w in all_arrows.items() if a[1] != "T"}
nodes = list(position)


def responses(arrows):
    """x = Bx + noise, so x = (I - B)^-1 noise. Entry [i, j]: total effect of j on i."""
    B = np.zeros((len(nodes), len(nodes)))
    for (cause, result), w in arrows.items():
        B[nodes.index(result), nodes.index(cause)] = w
    return np.linalg.inv(np.eye(len(nodes)) - B)


def slope(R, y, xs):
    """Exact regression coefficients of y on xs, from the covariance R R' (unit noise)."""
    C, ix = R @ R.T, [nodes.index(v) for v in xs]
    return np.linalg.solve(C[np.ix_(ix, ix)], C[ix, nodes.index(y)])


def descendants(arrows, v):
    return {v}.union(*(descendants(arrows, b) for a, b in arrows if a == v))


def paths(arrows, path="T"):
    """All routes from T to Y along arrows in either direction."""
    if path[-1] == "Y":
        yield path
        return
    for a, b in arrows:
        step = b if a == path[-1] else a if b == path[-1] else None
        if step and step not in path:
            yield from paths(arrows, path + step)


def is_open(arrows, path, held):
    for a, v, b in zip(path, path[1:], path[2:]):
        if a + v in arrows and b + v in arrows:                # collider: opens only when held fixed
            if not descendants(arrows, v) & set(held):
                return False
        elif v in held:                                        # chain or fork: closes when held fixed
            return False
    return True


def backdoor_ok(arrows, held):
    """No open path that starts with an arrow into T, and nothing in the set is caused by T."""
    leaks = [p for p in paths(arrows) if p[1] + "T" in arrows and is_open(arrows, p, held)]
    return not leaks and not descendants(arrows, "T") & set(held)


# --- compute ------------------------------------------------------------
arrows = cut_arrows if CUT else all_arrows
R = responses(arrows)
doing = responses(cut_arrows)[nodes.index("Y"), nodes.index("T")]
seeing = slope(R, "Y", ["T"])[0]
adjusted = slope(R, "Y", ["T", *ADJUST_FOR])[0]
rng = np.random.default_rng(1)
sample = rng.normal(size=(500, len(nodes))) @ R.T

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
for a, w in all_arrows.items():
    open_paths = [p for p in paths(arrows) if is_open(arrows, p, ADJUST_FOR) and (a in p or a[::-1] in p)]
    causal = [all(s + t in arrows for s, t in zip(p, p[1:])) for p in open_paths]
    color = "0.6" if not open_paths else "C2" if all(causal) else "C7"
    start, end = np.array(position[a[0]], float), np.array(position[a[1]], float)
    style = dict(arrowstyle="-|>", shrinkA=15, shrinkB=15, color=color, lw=2.5 if open_paths else 1.3,
                 ls="-" if a in arrows else ":")
    left.annotate("", end, start, arrowprops=style)
    left.text(*(start + end) / 2, f"{w:g}" if a in arrows else "cut", ha="center", backgroundcolor="white")
for v, (px, py) in position.items():
    color = {"T": "C6", "Y": "C0"}.get(v, "C3" if v in ADJUST_FOR else "white" if v in hidden else "0.45")
    left.scatter(px, py, s=620, color=color, edgecolor="0.45", ls="--" if v in hidden else "-", zorder=3)
    left.text(px, py, v, ha="center", va="center", weight="bold", color="0.3" if v in hidden else "white")
left.set(title=f"{GRAPH} (green: open causal path, red: open non-causal)", xlim=(-0.3, 2.3))
left.margins(y=0.25)
left.axis("off")

t = np.array([-4, 4])
right.scatter(sample[:, nodes.index("T")], sample[:, nodes.index("Y")], s=10, alpha=0.4, lw=0)
right.plot(t, seeing * t, color="C7", lw=2.5, label=f"seeing: {seeing:.2f}")
if ADJUST_FOR:
    name = f"adjusted for {', '.join(ADJUST_FOR)}"
    right.plot(t, adjusted * t, color="C3", lw=2.5, label=f"{name}: {adjusted:.2f}")
right.plot(t, doing * t, "k--", label=f"doing: {doing:.2f}")
right.set(title="slope of Y on T", xlabel="treatment T", ylabel="outcome Y", xlim=(-4, 4), ylim=(-5, 5))
right.legend()

print(f"doing: true effect   {doing:.3f}")
print(f"seeing: raw slope    {seeing:.3f}")
if GRAPH == "front door":
    print(f"front-door estimate  {slope(R, 'M', ['T'])[0] * slope(R, 'Y', ['M', 'T'])[0]:.3f}")
print("\nevery adjustment set of measured variables:")
measured = [v for v in nodes if v not in "TY" and v not in hidden]
for size in range(len(measured) + 1):
    for held in combinations(measured, size):
        verdict = "backdoor criterion holds" if backdoor_ok(arrows, held) else "not valid"
        print(f"  {'{' + ', '.join(held) + '}':<12}{slope(R, 'Y', ['T', *held])[0]:>7.3f}   {verdict}")
plt.show()
