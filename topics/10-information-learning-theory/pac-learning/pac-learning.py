"""PAC learning: how many examples are enough?

Learns a hidden rectangle from random examples, many times over, and compares
how often the result is too inaccurate with the exact risk and with the PAC bound.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --- knobs (same as on the page) ---------------------------------------
N = 60             # examples per sample
EPSILON = 0.1      # tolerated error
DELTA = 0.05       # accepted risk of a bad sample
TRAIN = "even"     # where training examples fall: even, middle, edges
TEST = "same"      # where test examples fall: same, even, middle, edges
RECTANGLE = (0.2, 0.25, 0.75, 0.85)  # the true rule: x0, y0, x1, y1
TRIALS = 6000
SEED = 1

SOURCES = {"even": stats.beta(1, 1), "middle": stats.beta(4, 4), "edges": stats.beta(0.5, 0.5)}
train = SOURCES[TRAIN]
test = train if TEST == "same" else SOURCES[TEST]
x0, y0, x1, y1 = RECTANGLE
rng = np.random.default_rng(SEED)


def probability(source, a0, b0, a1, b1):
    """Share of the data inside a rectangle (the two coordinates are independent)."""
    return (source.cdf(a1) - source.cdf(a0)) * (source.cdf(b1) - source.cdf(b0))


def tightest_rectangle(X, Y):
    """The learner, for many samples at once (one sample per row)."""
    inside = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
    low = [np.where(inside, Z, np.inf).min(axis=1) for Z in (X, Y)]
    high = [np.where(inside, Z, -np.inf).max(axis=1) for Z in (X, Y)]
    empty = ~inside.any(axis=1)                  # no positive example: learn an empty rectangle
    return [np.where(empty, 0, side) for side in (*low, *high)]


def exact_failure(n, eps, p):
    """P(error > eps). m of the n examples are positive; the learned rectangle covers a share
    W1*W2 of the true one, where W1 and W2 are ranges of m uniform numbers."""
    if eps >= p:
        return 0.0
    c, m = 1 - eps / p, np.arange(n + 1)
    range_cdf = m * c**(m - 1.0) - (m - 1) * c**m
    overlap = m * (m - 1) * (m * c**(m - 1.0) * (-np.log(c) - (1 - c))
                             - (m - 1) * c**m * (1 / c - 1 + np.log(c)))
    too_small = np.where(m < 2, 1.0, range_cdf + overlap)       # P(W1 * W2 < c), given m
    return stats.binom.pmf(m, n, p) @ too_small


def bound(n, eps):
    return np.minimum(1, 4 * (1 - eps / 4)**n)


# --- compute ------------------------------------------------------------
X, Y = train.rvs((2, TRIALS, N), random_state=rng)
learned = tightest_rectangle(X, Y)
errors = probability(test, *RECTANGLE) - probability(test, *learned)
p = probability(train, *RECTANGLE)
n_bound = int(np.ceil(4 / EPSILON * np.log(4 / DELTA)))
sizes = np.arange(1, int(1.15 * max(n_bound, N)))
exact = np.array([exact_failure(n, EPSILON, p) for n in sizes])
n_exact = sizes[np.argmax(exact <= DELTA)]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["sample", "errors"], ["risk", "risk"]], figsize=(9, 7.5),
                             height_ratios=[1.3, 1], layout="constrained")
a0, b0, a1, b1 = [side[0] for side in learned]
inside = (X[0] >= x0) & (X[0] <= x1) & (Y[0] >= y0) & (Y[0] <= y1)
ax["sample"].fill([x0, x1, x1, x0], [y0, y0, y1, y1], color="C7", alpha=0.3, label="missed region")
ax["sample"].fill([a0, a1, a1, a0], [b0, b0, b1, b1], color="#d6e6f9", ec="C0", lw=2, label="learned rectangle")
ax["sample"].plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="C2", lw=2, label="true rectangle")
ax["sample"].scatter(X[0][~inside], Y[0][~inside], s=12, color="0.6")
ax["sample"].scatter(X[0][inside], Y[0][inside], s=16, color="C0")
ax["sample"].set(title=f"one sample of {N} examples", xlabel="weight", ylabel="softness", xlim=(0, 1), ylim=(0, 1))
ax["sample"].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3)

edges = np.linspace(0, max(1.6 * EPSILON, np.quantile(errors, 0.995)), 41)
counts, _ = np.histogram(errors, edges)
middle = (edges[1:] + edges[:-1]) / 2
ax["errors"].bar(middle, counts / TRIALS, np.diff(edges) * 0.9, color=np.where(middle > EPSILON, "C7", "C0"))
ax["errors"].axvline(EPSILON, color="k", ls="--", lw=1.2)
ax["errors"].set(title=f"{np.mean(errors > EPSILON):.1%} of {TRIALS} samples miss ε", xlabel="true error of the learned rule",
                 ylabel="share of samples")

ax["risk"].semilogy(sizes, exact, "C0", lw=2, label="exact failure probability (same source)")
ax["risk"].semilogy(sizes, bound(sizes, EPSILON), "C1--", lw=2, label="bound 4(1 − ε/4)ⁿ")
ax["risk"].axhline(DELTA, color="C2", label="accepted risk δ")
ax["risk"].plot(N, max(np.mean(errors > EPSILON), 1e-9), "ko", label="simulation above")
ax["risk"].set(xlabel="examples n", ylabel="P(error > ε)", ylim=(6e-4, 1.5), xlim=(0, sizes[-1]))
ax["risk"].legend(loc="lower left")

print(f"P(true rectangle)         {p:.3f}")
print(f"P(error > ε), simulated   {np.mean(errors > EPSILON):.1%}")
print(f"P(error > ε), exact       {exact_failure(N, EPSILON, p):.1%}   (same source)")
print(f"P(error > ε), bound       {bound(N, EPSILON):.1%}")
print(f"examples needed           {n_exact} exactly, {n_bound} by the bound")
plt.show()
