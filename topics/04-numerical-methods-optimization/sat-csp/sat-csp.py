"""SAT & constraint satisfaction: map colouring by backtracking, and the random 3-SAT phase transition.

A random planar map is 3-coloured with no propagation, forward checking and arc consistency; then DPLL
(with and without unit propagation) solves random 3-SAT formulas for a range of clause-to-variable ratios.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
REGIONS = 30       # map regions (8 ... 30)
COLOURS = 3        # 3 or 4
N_VARS = 30        # 3-SAT variables (10 ... 40)
SEED = 1

ALPHAS = np.arange(2, 7.01, 0.25)
FORMULAS = 40      # per ratio, for DPLL with unit propagation
FORMULAS_PLAIN, CAP_PLAIN = 8, 5000   # plain backtracking is slow in pure Python: fewer formulas, lower cap
CAP = 20000
rng = np.random.default_rng(SEED)


def make_map(n, ar=1.9):
    """Random points kept 0.13 apart; neighbours = Gabriel graph (planar)."""
    pts = []
    while len(pts) < n:
        q = np.array([0.05 + (ar - 0.1) * rng.random(), 0.05 + 0.9 * rng.random()])
        if all(np.sum((q - p) ** 2) > 0.016 for p in pts):
            pts.append(q)
    P = np.array(pts)
    nb = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            m, r2 = (P[i] + P[j]) / 2, np.sum((P[i] - P[j]) ** 2) / 4
            if all(np.sum((P[k] - m) ** 2) >= r2 for k in range(n) if k not in (i, j)):
                nb[i].append(j); nb[j].append(i)
    return P, nb


def colour_map(nb, K, prop):
    """Backtracking over regions (most neighbours first); prop = 'none', 'fc' or 'ac'. Returns colours and counts."""
    n = len(nb)
    order = sorted(range(n), key=lambda v: (-len(nb[v]), v))
    col, stats = [-1] * n, {"assignments": 0, "backtracks": 0}
    dom = [set(range(K)) for _ in range(n)]

    def arc_consistent():                 # for "neighbours differ": drop c from u if a neighbour can only be c
        changed = True
        while changed:
            changed = False
            for u in range(n):
                if col[u] >= 0:
                    continue
                for w in nb[u]:
                    if len(dom[w]) == 1 and dom[w] <= dom[u]:
                        dom[u] -= dom[w]; changed = True
                        if not dom[u]:
                            return False
        return True

    def rec(k):
        nonlocal dom
        if k == n:
            return True
        v = order[k]
        for c in sorted(dom[v]):
            if prop == "none" and any(col[u] == c for u in nb[v]):
                continue
            stats["assignments"] += 1
            saved = [d.copy() for d in dom]
            col[v], dom[v] = c, {c}
            ok = True
            if prop != "none":
                for u in nb[v]:
                    if col[u] < 0:
                        dom[u].discard(c); ok = ok and bool(dom[u])
            if ok and prop == "ac":
                ok = arc_consistent()
            if ok and rec(k + 1):
                return True
            dom, col[v] = saved, -1
            stats["backtracks"] += 1
        return False

    return rec(0), col, stats


def random_3sat(n, m):
    """m clauses of 3 different variables, each negated with probability 1/2. Literal = 2*var + negated."""
    return [[2 * v + int(rng.random() < 0.5) for v in rng.choice(n, 3, replace=False)] for _ in range(m)]


def dpll(n, clauses, unit_prop, cap):
    """DPLL with a fixed order (most frequent variables first), true first. Returns (sat, decisions, capped)."""
    occ = [[] for _ in range(2 * n)]
    for c, cl in enumerate(clauses):
        for lit in cl:
            occ[lit].append(c)
    order = sorted(range(n), key=lambda v: (-len(occ[2 * v]) - len(occ[2 * v + 1]), v))
    val, trail, count = [0] * n, [], {"decisions": 0, "capped": False}   # val: 0 free, 1 true, 2 false

    def lit_value(lit):
        x = val[lit >> 1]
        return 0 if x == 0 else (1 if (x == 1) != bool(lit & 1) else -1)

    def set_lit(lit):
        val[lit >> 1] = 2 if lit & 1 else 1; trail.append(lit >> 1)

    def propagate(lit):                   # lit just became true: check the clauses of its negation
        queue = [lit ^ 1]
        while queue:
            false_lit = queue.pop()
            for c in occ[false_lit]:
                vals = [lit_value(x) for x in clauses[c]]
                if 1 in vals:
                    continue
                free = [x for x, s in zip(clauses[c], vals) if s == 0]
                if not free:
                    return False
                if len(free) == 1 and unit_prop:
                    set_lit(free[0]); queue.append(free[0] ^ 1)
        return True

    def rec():
        v = next((u for u in order if not val[u]), None)
        if v is None:
            return True
        for neg in (0, 1):
            if count["decisions"] >= cap:
                count["capped"] = True; return False
            count["decisions"] += 1
            mark, lit = len(trail), 2 * v + neg
            set_lit(lit)
            if propagate(lit) and rec():
                return True
            while len(trail) > mark:
                val[trail.pop()] = 0
            if count["capped"]:
                return False
        return False

    return rec(), count["decisions"], count["capped"]


P, nb = make_map(REGIONS)
maps = {p: colour_map(nb, COLOURS, p) for p in ("none", "fc", "ac")}
psat, med_up, med_plain = [], [], []
for a in ALPHAS:
    m = int(round(a * N_VARS))
    up = [dpll(N_VARS, random_3sat(N_VARS, m), True, CAP) for _ in range(FORMULAS)]
    plain = [dpll(N_VARS, random_3sat(N_VARS, m), False, CAP_PLAIN)[1] for _ in range(FORMULAS_PLAIN)]
    psat.append(np.mean([s for s, _, _ in up]))
    med_up.append(np.median([d for _, d, _ in up])); med_plain.append(np.median(plain))
psat = np.array(psat)

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 8), layout="constrained")
gs = fig.add_gridspec(3, 1, height_ratios=[1.3, 0.8, 0.9])
ax0, ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
solved, colours, st = maps["ac"]
for i in range(REGIONS):
    for j in nb[i]:
        if j > i:
            ax0.plot(*P[[i, j]].T, color="0.6", lw=1, zorder=1)
ax0.scatter(*P.T, s=180, c=[f"C{c}" if c >= 0 else "0.85" for c in colours], zorder=2, edgecolors="k", linewidths=0.5)
ax0.set(aspect="equal", xticks=[], yticks=[], title=f"{REGIONS} regions, {COLOURS} colours: "
        + ("coloured" if solved else f"no {COLOURS}-colouring") + " (arc consistency)")
ax0.grid(False)
ax1.plot(ALPHAS, psat, "o-", color="C0", ms=4)
ax1.axvline(4.27, color="0.6", ls="--", lw=1)
ax1.set(ylabel="P(satisfiable)", title=f"random 3-SAT, n = {N_VARS}")
ax2.semilogy(ALPHAS, med_up, "o-", color="C0", ms=4, label=f"DPLL + unit propagation ({FORMULAS} formulas)")
ax2.semilogy(ALPHAS, med_plain, "o-", color="C1", ms=4, label=f"plain backtracking ({FORMULAS_PLAIN} formulas, cap {CAP_PLAIN})")
ax2.axvline(4.27, color="0.6", ls="--", lw=1)
ax2.set(xlabel="clauses per variable alpha", ylabel="median decisions")
ax2.legend(fontsize=8)

for p, (ok, _, s) in maps.items():
    print(f"map, propagation {p:>4}: {'solved' if ok else 'no solution'}, "
          f"{s['assignments']} assignments, {s['backtracks']} backtracks")
k = np.flatnonzero((psat[:-1] >= 0.5) & (psat[1:] < 0.5))
if len(k):
    i = k[0]
    cross = ALPHAS[i] + (psat[i] - 0.5) / (psat[i] - psat[i + 1]) * 0.25
    print(f"3-SAT n = {N_VARS}: P(sat) crosses 50% at alpha = {cross:.2f}")
for a in (2.0, 4.5, 7.0):
    i = int(np.argmin(np.abs(ALPHAS - a)))
    print(f"  alpha = {a}: P(sat) = {psat[i]:.2f}, median decisions {med_up[i]:.0f} with UP, {med_plain[i]:.0f} without")
plt.show()
