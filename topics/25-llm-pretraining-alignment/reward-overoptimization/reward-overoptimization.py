"""Reward model overoptimization.

Fits a reward model to simulated comparisons, optimises against it with RL and
best-of-n sampling, and compares the proxy score with the true ("gold") score.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
REWARD_MODEL = "small"    # small (straight lines), medium (bends), large (all pairs of features)
COMPARISONS = 1000
ENSEMBLE = 1              # best-of-n only: the most pessimistic of this many reward models counts
DISTANCE = 2.6            # sqrt(KL) at which the RL policy is inspected
SEED = 1

D = 6                     # answer features: five of honest quality, the last one is the "gimmick"
GOLD_LINEAR = np.array([0.35] * 5 + [0.8])
GOLD_SQUARE = np.diag([0.0] * 5 + [-0.45])      # the gimmick helps at first, then hurts
PAIRS = {
    "small": [],
    "medium": [(i, i) for i in range(D)],
    "large": [(i, j) for i in range(D) for j in range(i + 1)],
}[REWARD_MODEL]


def quadratic(Z, linear, square):
    return Z @ linear + np.einsum("ni,ij,nj->n", Z, square, Z)


def fit_reward_model(rng):
    """Bradley-Terry: logistic regression on feature differences, by Newton's method."""
    A, B = rng.normal(size=(2, COMPARISONS, D))
    gold_gap = quadratic(A, GOLD_LINEAR, GOLD_SQUARE) - quadratic(B, GOLD_LINEAR, GOLD_SQUARE)
    a_wins = rng.random(COMPARISONS) < 1 / (1 + np.exp(-gold_gap))

    def features(Z):
        return np.column_stack([Z] + [Z[:, i] * Z[:, j] for i, j in PAIRS])

    X = np.where(a_wins, 1, -1)[:, None] * (features(A) - features(B))
    w = np.zeros(X.shape[1])
    for _ in range(6):
        p = 1 / (1 + np.exp(X @ w))             # probability of the choice that was NOT made
        w += np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + np.eye(len(w)), X.T @ p - w)
    square = np.zeros((D, D))
    for (i, j), v in zip(PAIRS, w[D:]):
        square[i, j] += v / 2
        square[j, i] += v / 2
    return w[:D], square


def mean_score(mean, cov, linear, square):
    """Average of a quadratic score over a bell curve, relative to the starting policy N(0, I)."""
    return linear @ mean + mean @ square @ mean + np.trace(square @ cov) - np.trace(square)


def rl_path(linear, square, farthest=4.1):
    """Optima of KL-regularised RL: start(z) * exp(strength * proxy(z)), for growing strength."""
    path, strength = [], 0.0
    while strength < 60:
        precision = np.eye(D) - 2 * strength * square
        if np.linalg.eigvalsh(precision)[0] < 0.02:       # the proxy rewards some direction without limit
            break
        cov = np.linalg.inv(precision)
        mean = cov @ (strength * linear)
        kl = 0.5 * (np.trace(cov) + mean @ mean - D + np.linalg.slogdet(precision)[1])
        path.append((np.sqrt(max(kl, 0)), mean_score(mean, cov, GOLD_LINEAR, GOLD_SQUARE),
                     mean_score(mean, cov, linear, square), mean[-1], np.sqrt(cov[-1, -1])))
        if path[-1][0] > farthest:
            break
        strength = 1.06 * strength + 0.02
    return np.array(path)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
models = [fit_reward_model(rng) for _ in range(ENSEMBLE)]
rl = rl_path(*models[0])                         # columns: distance, gold, proxy, gimmick mean, gimmick sd

answers = rng.normal(size=(20000, D))
proxy = np.min([quadratic(answers, *m) for m in models], axis=0)
gold = quadratic(answers, GOLD_LINEAR, GOLD_SQUARE)
order = np.argsort(proxy)
rank = np.arange(len(order) + 1) / len(order)
ns = np.unique(np.geomspace(1, 500, 25).astype(int))
bon = []
for n in ns:                                     # chance that the answer of a given rank is the best of n
    chance = np.diff(rank**n)
    bon.append((np.sqrt(max(np.log(n) - (n - 1) / n, 0)), chance @ gold[order] - gold.mean(),
                chance @ proxy[order] - proxy.mean()))
bon = np.array(bon)
X = np.column_stack([bon[:, 0], -bon[:, 0] ** 2])
alpha, beta = np.linalg.lstsq(X, bon[:, 1], rcond=None)[0]       # Gao et al.: gold = d (alpha - beta d)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 8), layout="constrained")
for curve, color, name in [(rl, "C1", "RL"), (bon, "C0", "best-of-n")]:
    top.plot(curve[:, 0], curve[:, 1], color=color, lw=2.5, label=f"{name}: true score")
    top.plot(curve[:, 0], curve[:, 2], color=color, ls="--", label=f"{name}: proxy score")
d = np.linspace(0, 4, 100)
top.plot(d, d * (alpha - beta * d), "k:", lw=1.2, label="fitted d(α − βd)")
top.axvline(DISTANCE, color="k", ls="--", lw=1)
top.axhline(0, color="0.5", lw=1)
top.set(title=f"{REWARD_MODEL} reward model, {COMPARISONS} comparisons", xlim=(0, 4), ylim=(-3, 5),
        xlabel="distance from the starting policy √KL", ylabel="score (start = 0)")
top.legend(loc="lower left")

s = np.linspace(-3.5, 7, 300)
here = rl[np.abs(rl[:, 0] - DISTANCE).argmin()]
for mean, sd, color, name in [(0, 1, "0.6", "answers of the starting model"),
                              (here[3], here[4], "C1", "answers after RL")]:
    density = np.exp(-((s - mean) / sd) ** 2 / 2) / sd / np.sqrt(2 * np.pi)
    bottom.fill_between(s, -4, -4 + 5 * np.minimum(density, 1.4), color=color, alpha=0.35, label=name)
linear, square = models[0]
bottom.plot(s, GOLD_LINEAR[-1] * s + GOLD_SQUARE[-1, -1] * s**2, "k", lw=2.5, label="true effect")
bottom.plot(s, linear[-1] * s + square[-1, -1] * s**2, color="C1", ls="--", lw=2.5,
            label="what the proxy believes")
bottom.set(xlabel="gimmick feature (length, flattery)", ylabel="effect on the score", xlim=(-3.5, 7),
           ylim=(-4, 4))
bottom.legend(loc="upper left")

best = rl[rl[:, 1].argmax()]
print(f"RL at distance {here[0]:.1f}:  proxy {here[2]:.2f}, true score {here[1]:.2f}")
print(f"RL peak:             true score {best[1]:.2f} at distance {best[0]:.1f}")
print(f"best of {ns[-1]}:         proxy {bon[-1, 2]:.2f}, true score {bon[-1, 1]:.2f}")
print(f"fit d(alpha - beta d): alpha {alpha:.2f}, beta {beta:.2f}")
plt.show()
