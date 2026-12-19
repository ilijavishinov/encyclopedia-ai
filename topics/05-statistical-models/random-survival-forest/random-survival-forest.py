"""Random survival forests.

Grows survival trees with the log-rank splitting rule on bootstrap samples,
averages their cumulative hazards and compares the ranking with a Cox model.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PATTERN = "interaction"   # interaction, u-shape, linear
TREES = 100
MIN_EVENTS = 8            # minimum number of events per leaf
N = 400                   # training patients
DROP_OUT = 0.2            # censoring rate per year
PATIENT = (0.5, 0.5)      # features of the patient whose survival curve is drawn
SEED = 1

HORIZON, SHAPE = 4, 1.4   # years of follow-up; Weibull shape of the true survival times
GRID = np.linspace(HORIZON / 40, HORIZON, 40)
rng = np.random.default_rng(SEED)


def log_risk(X):
    a, b = X.T
    return {"interaction": 1.5 * np.tanh(6 * a) * np.tanh(6 * b),     # same sign is bad, opposite signs are good
            "u-shape": 2.6 * (a**2 + b**2) - 1.8,
            "linear": 1.4 * a - 0.9 * b}[PATTERN] - 0.6


def sample(n):
    """True survival is S(t | x) = exp(-exp(log_risk) * t^SHAPE). Rows are sorted by time."""
    X = rng.uniform(-1, 1, (n, 2))
    t = (rng.exponential(size=n) / np.exp(log_risk(X))) ** (1 / SHAPE)
    censor = np.minimum(HORIZON, rng.exponential(1 / DROP_OUT, n) if DROP_OUT else np.inf)
    order = np.argsort(np.minimum(t, censor))
    return X[order], np.minimum(t, censor)[order], (t <= censor)[order]


def cumulative_hazard(t, event):
    """Nelson-Aalen: add up 1 / (number at risk) at every event, read off on the common time grid."""
    steps = np.cumsum(event / (len(t) - np.arange(len(t))))
    return np.r_[0, steps][np.searchsorted(t, GRID, side="right")]


def log_rank(left, event):
    """How different is the survival of the two sides? (patients sorted by time)"""
    n_at_risk = len(left) - np.arange(len(left))
    share_left = (left.sum() - np.r_[0, np.cumsum(left)[:-1]]) / n_at_risk
    observed_minus_expected = (left - share_left)[event].sum()
    variance = (share_left * (1 - share_left))[event].sum()
    return abs(observed_minus_expected) / np.sqrt(variance) if variance > 0 else 0


def grow(X, t, event):
    """Split at the most separating of 16 random cuts; stop when no cut leaves enough events on both sides."""
    best = (0, None, None)
    for feature in (0, 1):
        for cut in rng.choice(X[:, feature], 8):
            left = X[:, feature] <= cut
            if min(event[left].sum(), event[~left].sum()) >= MIN_EVENTS:
                best = max(best, (log_rank(left, event), feature, cut), key=lambda b: b[0])
    _, feature, cut = best
    if feature is None:
        return cumulative_hazard(t, event)
    left = X[:, feature] <= cut
    return feature, cut, grow(X[left], t[left], event[left]), grow(X[~left], t[~left], event[~left])


def predict(tree, X):
    """Cumulative hazard curve (one row per patient) from the leaf each patient falls into."""
    if isinstance(tree, np.ndarray):
        return np.tile(tree, (len(X), 1))
    feature, cut, low, high = tree
    left = X[:, feature] <= cut
    out = np.empty((len(X), len(GRID)))
    out[left], out[~left] = predict(low, X[left]), predict(high, X[~left])
    return out


def c_index(risk, t, event):
    """Share of comparable pairs in which the patient who failed first had the higher risk score."""
    comparable = event[:, None] & (t[:, None] < t)
    higher = (risk[:, None] > risk) + 0.5 * (risk[:, None] == risk)
    return higher[comparable].mean()


def fit_cox(X, t, event):
    """Newton's method on the partial likelihood, then the Breslow baseline cumulative hazard."""
    beta = np.zeros(X.shape[1])
    for _ in range(10):
        w = np.exp(X @ beta)
        at_risk = np.cumsum(w[::-1])[::-1]                             # sums over everyone still at risk
        mean = np.cumsum((w[:, None] * X)[::-1], 0)[::-1] / at_risk[:, None]
        second = np.cumsum((w[:, None, None] * X[:, :, None] * X[:, None])[::-1], 0)[::-1] / at_risk[:, None, None]
        information = (second - mean[:, :, None] * mean[:, None])[event].sum(0)
        beta += np.linalg.solve(information, (X - mean)[event].sum(0))
    return beta, np.r_[0, np.cumsum(event / at_risk)][np.searchsorted(t, GRID, side="right")]


# --- compute ------------------------------------------------------------
X, t, event = sample(N)
X_new, t_new, event_new = sample(500)
trees, oob_sum, oob_count = [], np.zeros(N), np.zeros(N)
for _ in range(TREES):
    rows = np.sort(rng.integers(0, N, N))                              # bootstrap, still sorted by time
    trees.append(grow(X[rows], t[rows], event[rows]))
    left_out = np.setdiff1d(np.arange(N), rows)
    oob_sum[left_out] += predict(trees[-1], X[left_out]).sum(1)
    oob_count[left_out] += 1


def forest_risk(points):
    return np.mean([predict(tree, points).sum(1) for tree in trees], axis=0)


beta, baseline = fit_cox(X, t, event)
side = np.linspace(-1, 1, 60)
pixels = np.stack(np.meshgrid(side, side), -1).reshape(-1, 2)
maps = {"forest": forest_risk(pixels), "Cox model": pixels @ beta, "true risk": log_risk(pixels)}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([list(maps), ["curve"] * 3], figsize=(9.5, 7), layout="constrained")
for name, risk in maps.items():
    rank = risk.argsort().argsort().reshape(60, 60)                    # colour by rank: comparable across models
    ax[name].imshow(rank, origin="lower", extent=(-1, 1, -1, 1), cmap="RdBu_r", alpha=0.7)
    ax[name].scatter(*X[event].T, s=5, color="k", alpha=0.6)
    ax[name].scatter(*X[~event].T, s=9, facecolor="none", edgecolor="0.4", lw=0.6)
    ax[name].plot(*PATIENT, "o", ms=10, color="C3", mec="white")
    ax[name].set(title=name, xlabel="feature 1")
    ax[name].grid(False)
patient = np.array([PATIENT])
single = np.array([predict(tree, patient)[0] for tree in trees])
for h in single[:40]:
    ax["curve"].plot(GRID, np.exp(-h), color="C0", lw=0.7, alpha=0.25)
ax["curve"].plot(GRID, np.exp(-single.mean(0)), color="C0", lw=3, label=f"forest, average of {TREES} trees")
ax["curve"].plot(GRID, np.exp(-baseline * np.exp(patient @ beta)), color="C1", lw=2.5, label="Cox model")
ax["curve"].plot(GRID, np.exp(-np.exp(log_risk(patient)) * GRID**SHAPE), "k--", label="truth")
ax["curve"].set(title="survival of the marked patient (thin: single trees)", xlabel="years", ylim=(0, 1.02))
ax["curve"].legend()

print(f"censored                 {1 - event.mean():.0%}")
for name, risk in [("forest", forest_risk(X_new)), ("Cox", X_new @ beta), ("perfect risk score", log_risk(X_new))]:
    print(f"C-index on new patients  {name:<20}{c_index(risk, t_new, event_new):.3f}")
seen = oob_count > 0
print(f"C-index out-of-bag       {'forest':<20}{c_index(oob_sum[seen] / oob_count[seen], t[seen], event[seen]):.3f}")
plt.show()
