"""AdaBoost: a weighted vote of very simple classifiers.

Every round fits the best single cut (a decision stump) to weighted points, gives it a vote, and makes
the points it got wrong heavier, so that the next stump takes care of them.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "circles"   # circles, moons, xor
LABEL_NOISE = 0.0     # share of training labels that are flipped, 0 to 0.25
ROUNDS = 200          # the page starts with 5 and stops at 300
SEED = 19

rng = np.random.default_rng(SEED)


def make_data(n):
    """The page's toy datasets. Labels are +1 and -1."""
    c, u = np.arange(n) % 2, rng.uniform(size=n)
    if DATASET == "xor":                        # opposite corners share a class
        X = rng.uniform(-0.9, 0.9, (n, 2))
        return X + 0.05 * np.sign(X), np.where(X[:, 0] * X[:, 1] < 0, 1, -1)
    if DATASET == "circles":                    # class +1 is the inner ring
        radius, angle, noise = np.where(c == 0, 0.8, 0.3), 2 * np.pi * u, 0.12
        X = np.c_[radius * np.cos(angle), radius * np.sin(angle)]
    else:                                       # two interleaved half circles
        t, side, noise = np.pi * u, 1 - 2 * c, 0.15
        X = 0.85 * np.c_[c + side * np.cos(t) - 0.5, 0.5 * c + side * np.sin(t) - 0.25]
    return X + rng.normal(0, noise, X.shape), 2 * c - 1


def best_stump(X, y, w):
    """The cut with the smallest weighted error: (error, feature, threshold, class above the threshold)."""
    best = (np.inf,)
    for f in range(2):
        order = X[:, f].argsort()
        x = X[order, f]
        cuts = np.r_[-np.inf, (x[1:] + x[:-1]) / 2]         # -inf: the same answer everywhere
        # Start below all points and predict +1 everywhere: every -1 is wrong. Each point that the rising
        # cut passes is now predicted -1, which adds its weight if it is a +1 and removes it if it is a -1.
        error = w[y == -1].sum() + np.r_[0, np.cumsum((w * y)[order])[:-1]]
        for above, e in ((1, error), (-1, 1 - error)):
            i = e.argmin()
            if e[i] < best[0]:
                best = (e[i], f, cuts[i], above)
    return best


def stump_predict(stump, X):
    _, f, cut, above = stump
    return np.where(X[:, f] > cut, above, -above)


# --- boost ----------------------------------------------------------------
X, y = make_data(200)
flipped = rng.uniform(size=200) < LABEL_NOISE
y = np.where(flipped, -y, y)
X_test, y_test = make_data(600)
w = np.full(200, 1 / 200)
F, F_test = np.zeros(200), np.zeros(600)        # the weighted vote so far
stumps, alphas, weights, history = [], [], [w], []
for _ in range(ROUNDS):
    stump = best_stump(X, y, w)
    error = np.clip(stump[0], 1e-10, 1 - 1e-10)
    alpha = np.log((1 - error) / error) / 2     # a small error earns a loud vote
    h = stump_predict(stump, X)
    w = w * np.exp(-alpha * y * h)              # wrong points get heavier, right points lighter
    w = w / w.sum()
    F += alpha * h
    F_test += alpha * stump_predict(stump, X_test)
    stumps.append(stump); alphas.append(alpha); weights.append(w)
    history.append((np.mean(np.sign(F) != y), np.mean(np.sign(F_test) != y_test), np.exp(-y * F).mean()))
history = np.array(history)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["early", "late"], ["curve", "curve"]], figsize=(10, 8.2),
                             height_ratios=[1.7, 1], layout="constrained")
low, high = X.min(axis=0) - 0.15, X.max(axis=0) + 0.15
gx, gy = np.linspace(low[0], high[0], 200), np.linspace(low[1], high[1], 200)
plane = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
for key, t in (("early", min(5, ROUNDS)), ("late", ROUNDS)):
    vote = sum(a * stump_predict(s, plane) for a, s in zip(alphas[:t], stumps)) / sum(alphas[:t])
    ax[key].imshow(vote.reshape(200, 200), origin="lower", extent=(low[0], high[0], low[1], high[1]),
                   cmap="RdBu", vmin=-1, vmax=1, alpha=0.6, aspect="equal")
    ax[key].contour(gx, gy, vote.reshape(200, 200), levels=[0], colors="k", linewidths=1.4)
    size = 4 + 130 * weights[t] / weights[t].max()
    for label, color in ((1, "C0"), (-1, "C1")):
        ax[key].scatter(*X[y == label].T, s=size[y == label], color=color, edgecolor="white", lw=0.5)
        ax[key].scatter([], [], s=30, color=color, label=f"class {label:+d}")
    ax[key].grid(False)
    ax[key].set_title(f"{t} rounds (point area = weight for the next round)")
ax["early"].legend(loc="upper right", frameon=True, framealpha=0.8, edgecolor="none")
rounds = np.arange(1, ROUNDS + 1)
for column, color, style, label in [(2, "0.6", "--", "exponential loss, a bound on the training error"),
                                    (1, "C1", "-", "test error"), (0, "C0", "-", "training error")]:
    ax["curve"].plot(rounds, history[:, column], style, color=color, label=label)
ax["curve"].set(title="error after every round", xlabel="round",
                ylim=(0, max(0.55, min(1, history[:, 2].max()))))
ax["curve"].legend()

print("round   stump error   vote α   training error   test error   exponential bound")
for t in sorted({1, 2, 5, 20, 50, ROUNDS}):
    if t <= ROUNDS:
        a, b, c = history[t - 1]
        print(f"{t:>5}   {stumps[t - 1][0]:11.3f}   {alphas[t - 1]:6.3f}   {a:14.1%}   {b:10.1%}   {c:17.3f}")
if flipped.any():
    print(f"the {flipped.mean():.0%} flipped points hold {w[flipped].sum():.0%} of the weight at the end")
plt.show()
