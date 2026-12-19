"""Uplift modelling.

Whom should a retention campaign contact? Compares targeting likely stayers,
likely leavers and the customers whose behaviour the offer actually changes.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
STRATEGY = "uplift trees"  # "response model", "churn model", "two models", "uplift trees"
CONTACTED = 0.25           # share of customers the budget allows
HARM = 0.3                 # how much the offer hurts "sleeping dogs"
N = 4000                   # customers in the randomized test campaign
COST = 0.05                # cost of one contact, as a fraction of a customer's value
TREES = 30
SEED = 1


def stay_probability(x, contacted):
    """x[:, 0]: activity, x[:, 1]: price sensitivity. The four corners are the four segments."""
    active, sensitive = 1 / (1 + np.exp(-(x.T - 0.5) / 0.05))
    sure, persuadable, lost, dog = (
        (0.90, 0.80, 0.12, 0.80 - HARM) if contacted else (0.90, 0.40, 0.10, 0.80))
    return (active * (1 - sensitive) * sure + active * sensitive * persuadable
            + (1 - active) * sensitive * lost + (1 - active) * (1 - sensitive) * dog)


def campaign(rng):
    """A randomized experiment: half the customers get the offer."""
    x, t = rng.random((N, 2)), rng.random(N) < 0.5
    stay = np.where(t, stay_probability(x, True), stay_probability(x, False))
    return x, t, rng.random(N) < stay


def grow(x, t, y, goal, depth=5, min_leaf=40):
    """A decision tree as a function. goal: "treated" or "control" (predict who stays in that arm)
    or "uplift" (split where the difference between the arms changes most)."""
    def value(n1, s1, n0, s0):              # what a leaf predicts
        p1, p0 = s1 / np.maximum(n1, 1), s0 / np.maximum(n0, 1)
        return {"treated": p1, "control": p0, "uplift": p1 - p0}[goal]

    counts = np.column_stack([t, t & y, ~t, ~t & y]).astype(float)
    leaf = value(*counts.sum(0))
    best = (1e-9, None, None)
    if depth and len(x) >= 2 * min_leaf:
        for feature in (0, 1):
            bins = np.minimum((x[:, feature] * 32).astype(int), 31)
            left = np.cumsum([np.bincount(bins, c, 32) for c in counts.T], axis=1)[:, :-1]
            right = counts.sum(0)[:, None] - left
            n_left, n_right = left[0] + left[2], right[0] + right[2]
            gain = (n_left * value(*left) ** 2 + n_right * value(*right) ** 2) / len(x) - leaf**2
            gain[np.minimum(n_left, n_right) < min_leaf] = -1
            if gain.max() > best[0]:
                best = (gain.max(), feature, (gain.argmax() + 1) / 32)
    _, feature, cut = best
    if feature is None:
        return lambda q: np.full(len(q), leaf)
    go = x[:, feature] < cut
    low, high = (grow(x[s], t[s], y[s], goal, depth - 1, min_leaf) for s in (go, ~go))
    return lambda q: np.where(q[:, feature] < cut, low(q), high(q))


def forest(rng, x, t, y, goal):
    trees = []
    for _ in range(TREES):
        rows = rng.integers(0, N, N)
        trees.append(grow(x[rows], t[rows], y[rows], goal))
    return lambda q: np.mean([tree(q) for tree in trees], axis=0)


def gain_curve(order, uplift):
    """Extra customers kept per 1000 when contacting the first k in `order`."""
    return np.r_[0, np.cumsum(uplift[order])] / len(order) * 1000


def qini_estimate(score, t, y, steps=40):
    """The same curve without knowing the truth: compare the two arms among the top-ranked customers."""
    order, curve = np.argsort(-score), [0.0]
    for share in np.arange(1, steps + 1) / steps:
        top = order[: int(share * len(order))]
        arm = t[top]
        curve.append(share * 1000 * (y[top][arm].mean() - y[top][~arm].mean()))
    return np.linspace(0, 1, steps + 1), np.array(curve)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
train, test = campaign(rng), campaign(rng)
responds, stays, uplift_model = (forest(rng, *train, goal) for goal in ("treated", "control", "uplift"))
scores = {
    "response model": responds,                    # contact those most likely to stay
    "churn model": lambda q: -stays(q),            # contact those most likely to leave
    "two models": lambda q: responds(q) - stays(q),
    "uplift trees": uplift_model,
}
side = (np.arange(60) + 0.5) / 60                  # the whole market, on a fine grid
market = np.array([(a, b) for b in side for a in side])
true_uplift = stay_probability(market, True) - stay_probability(market, False)
orders = {name: np.argsort(-score(market)) for name, score in scores.items()}
orders["perfect knowledge"] = np.argsort(-true_uplift)
curves = {name: gain_curve(order, true_uplift) for name, order in orders.items()}
share = np.linspace(0, 1, len(market) + 1)
k = round(CONTACTED * len(market))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["truth", "who"], ["curve", "curve"]], figsize=(9.5, 9.5), layout="constrained")
limits = dict(cmap="RdBu", vmin=-0.5, vmax=0.5, origin="lower", extent=(0, 1, 0, 1))
fig.colorbar(ax["truth"].imshow(true_uplift.reshape(60, 60), **limits), ax=ax["truth"], shrink=0.7)
chosen = np.full(len(market), np.nan)
chosen[orders[STRATEGY][:k]] = true_uplift[orders[STRATEGY][:k]]
ax["who"].set_facecolor("0.8")
ax["who"].imshow(chosen.reshape(60, 60), **limits)
ax["truth"].set(title="true effect of the offer on staying", ylabel="price sensitivity")
ax["who"].set(title=f"contacted by: {STRATEGY} (grey: left alone)")
for key in ("truth", "who"):
    ax[key].set(xlabel="activity")
    ax[key].grid(False)
    for a, b, name in [(0.75, 0.25, "sure things"), (0.75, 0.75, "persuadables"),
                       (0.25, 0.75, "lost causes"), (0.25, 0.25, "sleeping dogs")]:
        ax[key].text(a, b, name, ha="center", weight="bold", color="k")

for (name, curve), color in zip(curves.items(), ["C1", "C6", "C3", "C2", "k"]):
    ax["curve"].plot(share, curve, color=color, ls="--" if color == "k" else "-", label=name)
ax["curve"].plot(*qini_estimate(scores[STRATEGY](test[0]), *test[1:]), "o", ms=4, color="0.5", zorder=1,
                 label=f"{STRATEGY}: estimate from a test campaign")
ax["curve"].plot([0, 1], [0, curves["uplift trees"][-1]], color="0.6", ls=":", label="random contacts")
ax["curve"].axvline(CONTACTED, color="0.4", lw=1)
ax["curve"].set(title="uplift (Qini) curves", xlabel="share of customers contacted",
                ylabel="extra customers kept per 1000")
ax["curve"].legend(ncols=2)

print(f"contacting {CONTACTED:.0%} of 1000 customers at a cost of {COST:g} customer values each")
for name, curve in curves.items():
    profit = curve - COST * 1000 * share
    print(f"{name:<18} keeps {curve[k]:5.1f} extra, profit {profit[k]:5.1f}; "
          f"best budget {share[profit.argmax()]:4.0%} with profit {profit.max():5.1f}")
print(f"contacting everyone keeps {curves['uplift trees'][-1]:.1f} extra, profit {profit[-1]:.1f}")
plt.show()
