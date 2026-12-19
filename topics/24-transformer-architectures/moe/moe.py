"""Mixture of Experts: a router and a few specialists.

Fits a wiggly curve with small linear experts. A softmax router sends every
input to its top-k experts, and a load-balancing loss keeps more of them busy.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EXPERTS = 6
TOP_K = 1              # experts that run for each input, 1 to 3
BALANCE = 0.01         # weight lambda of the load-balancing loss; 0 switches it off
LEARNING_RATE = 0.03
STEPS = 20_000
BATCH = 64
SEED = 23

rng = np.random.default_rng(SEED)
TOP_K = min(TOP_K, EXPERTS)


def target(x):
    return np.sin(3 * x) + 0.5 * np.sin(9 * x) * np.where(x > 0, 1, 0.4) + 0.3 * x


def route(x):
    """Router probabilities g, and the weights w of the experts that run (0 for all others)."""
    scores = 4 * np.outer(x, gate[:, 0]) + gate[:, 1]
    g = np.exp(scores - scores.max(axis=1, keepdims=True))
    g /= g.sum(axis=1, keepdims=True)
    chosen = np.zeros_like(g)
    np.put_along_axis(chosen, np.argsort(-g, axis=1)[:, :TOP_K], 1, axis=1)
    w = g * chosen
    if TOP_K > 1:
        w /= w.sum(axis=1, keepdims=True)
    # For k = 1 the weight stays g_e (Switch Transformer). Renormalized it would always be 1,
    # and then the router would learn nothing from the error.
    return g, chosen, w


def experts(x):
    """Every expert is a line a*x + b. (Real MoE layers compute only the chosen ones.)"""
    return np.outer(x, lines[:, 0]) + lines[:, 1]


def train_step(x, y):
    g, chosen, w = route(x)
    out = experts(x)
    prediction = (w * out).sum(axis=1, keepdims=True)
    error = prediction - y[:, None]

    d_out = error * w                                   # an expert learns only from inputs it handled
    if TOP_K == 1:
        d_g = error * out * chosen
    else:                                               # chain rule through w = g / sum(chosen g)
        d_g = error * chosen * (out - prediction) / (g * chosen).sum(axis=1, keepdims=True)
    load = np.bincount(g.argmax(axis=1), minlength=EXPERTS) / len(x)
    d_g = d_g + BALANCE * EXPERTS * load                # the aux loss makes busy experts less likely
    d_score = g * (d_g - (d_g * g).sum(axis=1, keepdims=True))        # softmax derivative

    features = np.c_[x, np.ones(len(x))]
    lines[:] -= 10 * LEARNING_RATE * d_out.T @ features / len(x)
    gate[:] -= 3 * LEARNING_RATE * d_score.T @ (features * [4, 1]) / len(x)
    return np.mean(error**2)


# --- train --------------------------------------------------------------
x = rng.uniform(-1, 1, 300)
y = target(x) + rng.normal(0, 0.05, len(x))
gate = rng.normal(0, [0.3, 0.1], (EXPERTS, 2))          # slope and offset of each router score
lines = rng.normal(0, 0.5, (EXPERTS, 2))                # slope and offset of each expert
history = []
for step in range(STEPS):
    batch = rng.integers(0, len(x), BATCH)
    history.append(train_step(x[batch], y[batch]))

g, chosen, w = route(x)
mse = np.mean(((w * experts(x)).sum(axis=1) - y) ** 2)
load = chosen.mean(axis=0) / TOP_K                      # fraction of the work done by each expert
aux = EXPERTS * load @ g.mean(axis=0)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["fit", "fit"], ["router", "router"], ["load", "loss"]], figsize=(9, 9),
                             height_ratios=[2.2, 1, 1.2], layout="constrained")
grid = np.linspace(-1, 1, 600)
g, chosen, w = route(grid)
colors = [f"C{e}" for e in range(EXPERTS)]
for e in range(EXPERTS):
    ax["fit"].fill_between(grid, -2, 2, where=g.argmax(axis=1) == e, color=colors[e], alpha=0.15, lw=0,
                           step="mid")
    if TOP_K > 1:                                       # each expert's own line where it is used
        part = np.where(chosen[:, e] > 0, experts(grid)[:, e], np.nan)
        ax["fit"].plot(grid, part, "--", color=colors[e], lw=1.3)
ax["fit"].scatter(x, y, s=6, color="0.5", alpha=0.6, label="data")
ax["fit"].plot(grid, (w * experts(grid)).sum(axis=1), "k", lw=2, label="MoE output")
ax["fit"].set(title=f"fit with {EXPERTS} experts, top-{TOP_K} (background colour: most likely expert)",
              xlim=(-1, 1), ylim=(-2, 2), ylabel="y")
ax["fit"].legend(loc="upper left")
ax["router"].stackplot(grid, g.T, colors=colors, alpha=0.75)
ax["router"].set(title="router probabilities (stacked)", xlabel="input x", xlim=(-1, 1), ylim=(0, 1))
ax["load"].bar([f"E{e + 1}" for e in range(EXPERTS)], load, color=colors)
ax["load"].axhline(1 / EXPERTS, color="0.3", ls="--", lw=1.2, label="equal load")
ax["load"].set(title="share of the inputs per expert", ylim=(0, max(0.5, *load) * 1.1))
ax["load"].legend()
smooth = np.array(history)[:STEPS // 100 * 100].reshape(-1, 100).mean(axis=1)
ax["loss"].semilogy(np.arange(len(smooth)) * 100, smooth, "C0")
ax["loss"].set(title="training error (mean of 100 steps)", xlabel="step", ylabel="MSE")

print(f"steps               {STEPS}")
print(f"MSE                 {mse:.4f}  (noise alone: {0.05**2:.4f})")
print(f"aux loss / lambda   {aux:.2f}  (1 = average probabilities are balanced)")
print(f"load per expert     " + "  ".join(f"{v:.0%}" for v in load))
print(f"unused experts      {(load < 0.005).sum()} of {EXPERTS}")
plt.show()
