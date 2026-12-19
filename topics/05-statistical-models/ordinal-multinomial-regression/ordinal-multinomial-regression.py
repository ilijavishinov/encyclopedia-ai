"""Ordinal & multinomial regression.

Fits hotel ratings (bad, fair, good, excellent) in two ways: one hidden dial with
cut-points, and one separate score per class, and checks which is closer to the truth.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TRUTH = "ordered"   # ordered (x shifts everyone upward), polarizing (more bad AND more excellent)
EFFECT = 1.2        # true effect of x
N = 100
X_SHOWN = 1.0       # x at which the hidden dial is drawn
SEED = 2

CLASSES, COLORS = ["bad", "fair", "good", "excellent"], ["C7", "C3", "C0", "C2"]
CUTS = np.array([-1.6, 0.0, 1.6])


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def slices(z):
    """Class probabilities: differences of neighbouring cumulative curves (one row per case)."""
    c = sigmoid(z)
    return np.diff(np.column_stack([np.zeros(len(c)), c, np.ones(len(c))]), axis=1)


def true_probabilities(x):
    if TRUTH == "ordered":
        return slices(CUTS - EFFECT * x[:, None])
    return slices(CUTS / np.exp(0.6 * EFFECT * x[:, None]))   # x widens the spread instead of moving the dial


def ordinal(w, x):
    """w = three cut-points and one slope. Returns P and dP/dw."""
    z = w[:3] - w[3] * x[:, None]
    g = sigmoid(z) * (1 - sigmoid(z))
    d_cum = np.zeros((len(x), 5, 4))                          # derivatives of the cumulative probabilities
    d_cum[:, [1, 2, 3], [0, 1, 2]] = g
    d_cum[:, 1:4, 3] = -g * x[:, None]
    return np.maximum(slices(z), 1e-12), np.diff(d_cum, axis=1)


def multinomial(w, x):
    """w = intercept and slope of every class except the first, whose score is fixed at 0."""
    scores = np.column_stack([np.zeros(len(x)), w[::2] + w[1::2] * x[:, None]])
    P = np.exp(scores - scores.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    d_score = P[:, :, None] * (np.eye(4)[None] - P[:, None, :])
    features = np.column_stack([np.ones(len(x)), x])
    return np.maximum(P, 1e-12), (d_score[:, :, 1:, None] * features[:, None, None, :]).reshape(len(x), 4, 6)


def maximum_likelihood(model, w, x, y):
    """Fisher scoring: Newton steps with the expected curvature, halved until the fit improves."""
    def log_likelihood(w):
        in_order = model is not ordinal or (np.diff(w[:3]) > 0).all()
        return np.log(model(w, x)[0][np.arange(len(x)), y]).sum() if in_order else -np.inf

    best = log_likelihood(w)
    for _ in range(50):
        P, dP = model(w, x)
        gradient = (dP[np.arange(len(x)), y] / P[np.arange(len(x)), y, None]).sum(0)
        information = np.einsum("ika,ikb,ik->ab", dP, dP, 1 / P)
        step = np.linalg.solve(information + 1e-6 * np.eye(len(w)), gradient)
        while log_likelihood(w + step) < best and abs(step).max() > 1e-12:
            step = step / 2
        gain = log_likelihood(w + step) - best
        w, best = w + step, best + gain
        if gain < 1e-9:
            break
    return w, 2 * len(w) - 2 * best


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
x = rng.uniform(-3, 3, N)
y = (rng.random((N, 1)) > true_probabilities(x).cumsum(1)).sum(1)
w_ord, aic_ord = maximum_likelihood(ordinal, np.array([-1.0, 0, 1, 0]), x, y)
w_mul, aic_mul = maximum_likelihood(multinomial, np.zeros(6), x, y)

g = np.linspace(-3, 3, 121)
P_true, P_ord, P_mul = true_probabilities(g), ordinal(w_ord, g)[0], multinomial(w_mul, g)[0]
distance = {name: np.mean((P_true * np.log(P_true / P)).sum(1)) for name,
            P in [("ordinal", P_ord), ("multinomial", P_mul)]}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(9, 7.5), height_ratios=[1.3, 1], layout="constrained")
for a, P, name in [(ax[0, 0], P_ord, "ordinal"), (ax[0, 1], P_mul, "multinomial")]:
    a.stackplot(g, P.T, colors=COLORS, alpha=0.45, labels=CLASSES)
    a.plot(g, P_true.cumsum(1)[:, :3], "k--", lw=1.2)
    a.set(title=f"{name} model (dashed: truth)", xlabel="x: quality of the room",
          ylabel="probability (stacked)", ylim=(0, 1))
ax[0, 0].legend(loc="lower left", frameon=True)

dial = np.linspace(-7, 7, 800)                                # hidden satisfaction at x = X_SHOWN
density = sigmoid(dial - w_ord[3] * X_SHOWN) * (1 - sigmoid(dial - w_ord[3] * X_SHOWN))
edges = np.r_[-np.inf, w_ord[:3], np.inf]
ax[1, 0].plot(dial, density, "k")
for k in range(4):
    inside = (dial >= edges[k]) & (dial <= edges[k + 1])
    ax[1, 0].fill_between(dial[inside], density[inside], color=COLORS[k], alpha=0.45)
for cut in w_ord[:3]:
    ax[1, 0].axvline(cut, color="0.4", ls="--", lw=1)
ax[1, 0].set(title=f"ordinal: hidden dial and cut-points at x = {X_SHOWN:g}", xlabel="satisfaction",
             ylabel="density")

scores = np.column_stack([np.zeros(len(g)), w_mul[::2] + w_mul[1::2] * g[:, None]])
for k in range(4):
    ax[1, 1].plot(g, scores[:, k], color=COLORS[k], lw=2.2, label=CLASSES[k])
ax[1, 1].set(title="multinomial: one score per class", xlabel="x: quality of the room", ylabel="score")
ax[1, 1].legend()

print("              AIC   distance from the truth (KL)")
print(f"ordinal     {aic_ord:6.1f}  {distance['ordinal']:.4f}")
print(f"multinomial {aic_mul:6.1f}  {distance['multinomial']:.4f}")
print(f"cut-points {np.round(w_ord[:3], 2)}, slope {w_ord[3]:.2f}, "
      f"cumulative odds ratio {np.exp(w_ord[3]):.2f}")
print(f"ordinal probabilities at x = {X_SHOWN:g}: {np.round(ordinal(w_ord, np.array([X_SHOWN]))[0][0], 2)}")
plt.show()
