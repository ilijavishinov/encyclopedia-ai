"""Molecules as graphs: circular fingerprints, a linear model, a forest, and two ways to split.

Molecules are built on a hexagonal grid from eight skeletons. Their made-up property depends
on single atoms, on a pair of bonded atoms and on one either-or effect.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TRAINING = 200           # molecules used for training
PROPERTY = "both"         # atoms, pattern (nitrogen bonded to oxygen), both (plus the either-or bonus)
RADIUS = 2                # rounds of neighbourhoods in the fingerprint
FOREST = False            # True: random forest on the same fingerprint instead of ridge regression
SCAFFOLD_SPLIT = False    # True: hold out two whole skeletons instead of random molecules
SEED = 1
MOLECULES, FAMILIES, HELD, TOP, NOISE, TREES = 900, 8, (3, 7), 48, 0.3, 20
ELEMENTS, WEIGHT = "CNOS", {"C": 0.3, "N": -0.9, "O": -1.2, "S": 0.6}
STEPS = np.c_[np.cos(np.pi / 3 * np.arange(6)), np.sin(np.pi / 3 * np.arange(6))].round(6)


def skeleton(seed, close_rings):
    """A backbone on a hexagonal grid; half of the families get a ring."""
    rng = np.random.default_rng(seed)
    place, bonds = {(0.0, 0.0): 0}, []
    point = [(0.0, 0.0)]
    while len(point) < 5 + rng.integers(5):
        spot = tuple(np.round(np.array(point[-1]) + STEPS[rng.integers(6)], 6))
        if spot in place:
            continue
        place[spot], _ = len(point), bonds.append((len(point) - 1, len(point)))
        point.append(spot)
    if close_rings:
        for a, p in enumerate(point):
            for step in STEPS:
                b = place.get(tuple(np.round(np.array(p) + step, 6)))
                if b is not None and b > a + 1 and (a, b) not in bonds:
                    bonds.append((a, b))
    return point, bonds, place


SKELETONS = [skeleton(13 * f + 3, f % 2 == 0) for f in range(FAMILIES)]


def in_ring(n, bonds, neighbours):
    """An atom sits in a ring if one of its bonds is not a bridge."""
    ring = np.zeros(n, bool)
    for a, b in bonds:
        seen, stack = {a}, [a]
        while stack:
            u = stack.pop()
            for v in neighbours[u]:
                if {u, v} != {a, b} and v not in seen:
                    seen.add(v)
                    stack.append(v)
        if b in seen:
            ring[a] = ring[b] = True
    return ring


def molecule(family, rng):
    """A skeleton with a few extra atoms hung on it; every family has its own taste in atoms."""
    point, bonds, place = SKELETONS[family]
    point, bonds, place = list(point), list(bonds), dict(place)
    for _ in range(20):
        if len(point) >= len(SKELETONS[family][0]) + 1 + rng.integers(4):
            break
        a = rng.integers(len(point))
        spot = tuple(np.round(np.array(point[a]) + STEPS[rng.integers(6)], 6))
        if spot in place:
            continue
        place[spot] = len(point)
        bonds.append((int(a), len(point)))
        point.append(spot)
    usual = rng.choice(list(ELEMENTS), len(point), p=[0.62, 0.19, 0.114, 0.076])
    element = np.where(rng.random(len(point)) < 0.3, ELEMENTS[family % 4], usual)
    neighbours = [[] for _ in point]
    for a, b in bonds:
        neighbours[a].append(b)
        neighbours[b].append(a)
    return dict(xy=np.array(point), bonds=bonds, element=element, neighbours=neighbours, family=family,
                ring=in_ring(len(point), bonds, neighbours))


def labels(m):
    """The neighbourhood of every atom, at radius 0, 1 and 2."""
    now = [e + (" in a ring" if r else "") for e, r in zip(m["element"], m["ring"])]
    out = [now]
    for _ in range(2):
        now = [f"{s} [{' '.join(sorted(now[b] for b in nb))}]" for s, nb in zip(now, m["neighbours"])]
        out.append([str(hash(s) % 2**32) for s in now])
    return out


def value(m, rng):
    """The made-up property."""
    y = sum(WEIGHT[e] for e in m["element"])
    pair = sum(e == "N" and any(m["element"][b] == "O" for b in nb) for e, nb in zip(m["element"], m["neighbours"]))
    if PROPERTY != "atoms":
        y += 2 * pair                                            # a pair of atoms: invisible at radius 0
    if PROPERTY == "both":
        y += 2.5 * ("O" in m["element"] or m["ring"].any())      # either one helps, both together help no more
    return y + rng.normal(0, NOISE)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
mols = [molecule(i % FAMILIES, rng) for i in range(MOLECULES)]
for m in mols:
    m["labels"] = labels(m)
y = np.array([value(m, rng) for m in mols])

vocabulary = []
for r in range(3):
    seen = {}
    for m in mols:
        for s in m["labels"][r]:
            seen[s] = seen.get(s, 0) + 1
    common = sorted((c for c in seen.items() if c[1] >= 10), key=lambda c: -c[1])
    vocabulary.append([s for s, _ in common[:99 if r == 0 else TOP]])


def fingerprint(m, radius):
    return np.array([list(m["labels"][r]).count(s) for r in range(radius + 1) for s in vocabulary[r]])


def split(rng):
    family = np.array([m["family"] for m in mols])
    if SCAFFOLD_SPLIT:
        test = np.flatnonzero(np.isin(family, HELD))
        return rng.permutation(np.flatnonzero(~np.isin(family, HELD)))[:TRAINING], test
    order = rng.permutation(MOLECULES)
    return order[:TRAINING], order[600:]


def grow(X, target, depth, rng):
    """One regression tree: at every node try a third of the slots and keep the best cut."""
    if depth == 0 or len(target) < 4:
        return target.mean()
    best = (target.var() * len(target), None, None)
    for f in rng.choice(X.shape[1], max(4, X.shape[1] // 3), replace=False):
        order = np.argsort(X[:, f], kind="stable")
        value, sorted_target = X[order, f], target[order]
        total, square = np.cumsum(sorted_target), np.cumsum(sorted_target**2)
        left = np.arange(1, len(target))
        right = len(target) - left
        spread = (square[:-1] - total[:-1]**2 / left) + (square[-1] - square[:-1] - (total[-1] - total[:-1])**2 / right)
        spread = np.where((value[:-1] < value[1:]) & (left >= 2) & (right >= 2), spread, np.inf)
        k = int(spread.argmin())
        if spread[k] < best[0]:
            best = (spread[k], f, (value[k] + value[k + 1]) / 2)
    if best[1] is None:
        return target.mean()
    side = X[:, best[1]] <= best[2]
    return (best[1], best[2], grow(X[side], target[side], depth - 1, rng), grow(X[~side], target[~side], depth - 1, rng))


def ask(tree, X):
    if not isinstance(tree, tuple):
        return np.full(len(X), tree)
    side, out = X[:, tree[0]] <= tree[1], np.empty(len(X))
    out[side], out[~side] = ask(tree[2], X[side]), ask(tree[3], X[~side])
    return out


def fit(X, target, rng):
    if not FOREST:
        w = np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ target)
        return lambda Z: Z @ w
    trees = []
    for _ in range(TREES):
        take = rng.integers(len(X), size=len(X))                 # a bootstrap sample for every tree
        trees.append(grow(X[take], target[take], 8, rng))
    return lambda Z: np.mean([ask(t, Z) for t in trees], 0)


def r2(guess, true):
    return 1 - ((guess - true)**2).sum() / ((true - true.mean())**2).sum()


X = np.array([np.r_[1, fingerprint(m, RADIUS)] for m in mols])
train, test = split(np.random.default_rng([SEED, 1]))
guess = fit(X[train], y[train], rng)
score, train_score = r2(guess(X[test]), y[test]), r2(guess(X[train]), y[train])

sizes, curve = [40, 80, 160, 320, 500], {}
for name in ("radius 0", "radius 1", "radius 2", "forest, radius 2"):
    FOREST, RADIUS = name.startswith("forest"), int(name[-1])
    Z = np.array([np.r_[1, fingerprint(m, RADIUS)] for m in mols])
    curve[name] = []
    for TRAINING in sizes:
        tr, te = split(np.random.default_rng([SEED, 1]))
        curve[name].append(r2(fit(Z[tr], y[tr], rng)(Z[te]), y[te]))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["mols", "fit"], ["mols", "curve"]], figsize=(11, 5.6), width_ratios=[1.2, 1],
                             layout="constrained")
colour = {"C": "0.6", "N": "C0", "O": "C3", "S": "C8"}
for k, i in enumerate(test[:6]):
    m, (ox, oy) = mols[i], (7.5 * (k % 3), -7.5 * (k // 3))
    xy = m["xy"] - m["xy"].mean(0) + (ox, oy)
    for a, b in m["bonds"]:
        ax["mols"].plot(*xy[[a, b]].T, "-", color="0.4", lw=1.5, zorder=1)
    ax["mols"].scatter(*xy.T, c=[colour[e] for e in m["element"]], s=90, zorder=2, edgecolors="none")
    for (px, py), e in zip(xy, m["element"]):
        if e != "C":
            ax["mols"].annotate(e, (px, py), ha="center", va="center", fontsize=7, color="white", weight="bold")
    ax["mols"].annotate(f"{y[i]:.1f} → {guess(X[i:i + 1])[0]:.1f}", (ox, oy - 3.4), ha="center", fontsize=9)
ax["mols"].set(title="six test molecules: true → predicted", xticks=[], yticks=[], aspect="equal")
ax["fit"].plot(y[test], guess(X[test]), "o", ms=3, alpha=0.5)
lo, hi = y[test].min() - 0.5, y[test].max() + 0.5
ax["fit"].plot([lo, hi], [lo, hi], "k:", lw=1)
ax["fit"].set(title=f"R² = {score:.2f} (training: {train_score:.2f})", xlabel="true property", ylabel="predicted")
for name, values in curve.items():
    ax["curve"].semilogx(sizes, values, "o-", label=name)
ax["curve"].set(title=f"split: {'two skeletons held out' if SCAFFOLD_SPLIT else 'random'}",
                xlabel="molecules used for training", ylabel="R² on the test set", ylim=(min(0, *sum(curve.values(), [])), 1))
ax["curve"].legend(fontsize=8)

print(f"fingerprint slots: {X.shape[1] - 1}")
print(f"R² on the test set: {score:.2f}   on the training molecules: {train_score:.2f}")
for name, values in curve.items():
    print(f"{name:17s} " + "  ".join(f"{n}:{v:5.2f}" for n, v in zip(sizes, values)))
plt.show()
