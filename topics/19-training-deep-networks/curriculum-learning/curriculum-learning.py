"""Curriculum learning: easy examples first.

Fits the frequency of a noisy sine wave by gradient descent. Examples with a small
input x are easy. The order in which examples are added decides which valley of the
loss the training ends up in.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ORDER = "easy first"   # easy first, all at once, growing set in random order, hard first
PROBLEM = "frequency"  # frequency (many valleys) or slope (one valley)
START = 1.0            # starting guess, 0.3 to 6
PACING = 0.8           # fraction of the training spent growing the training set
LONGEST_X = 10.0
SHOW_STEP = 40         # training step drawn in the first two panels
SEED = 1

N, STEPS, LEARNING_RATE, FIRST_SHARE, TRUE = 80, 200, 0.1, 0.05, 3.0
ORDERS = ["easy first", "all at once", "growing set in random order", "hard first"]
rng = np.random.default_rng(SEED)


def model(w, x):
    """Prediction and its derivative with respect to w."""
    if PROBLEM == "frequency":
        return np.sin(w * x), np.cos(w * x) * x
    return w * 3 * x / LONGEST_X, np.broadcast_to(3 * x / LONGEST_X, np.broadcast(w, x).shape)


def training_set(order, step):
    """Indices of the examples in use at this step. Index 0 is the easiest example."""
    share = min(1, FIRST_SHARE + (1 - FIRST_SHARE) * step / (PACING * STEPS))
    m = max(3, round(share * N))
    return {"easy first": np.arange(m), "all at once": np.arange(N),
            "growing set in random order": shuffled[:m], "hard first": np.arange(N - m, N)}[order]


def train(starts, order):
    """Gradient descent from many starting guesses at once. Returns every step: (STEPS + 1, starts)."""
    w = np.array(starts, float)
    path = [w.copy()]
    for step in range(STEPS):
        use = training_set(order, step)
        prediction, slope = model(w[:, None], x[use])
        gradient = np.mean(2 * (prediction - y[use]) * slope, axis=1)
        w -= LEARNING_RATE * (1 - step / STEPS) * np.clip(gradient, -1, 1)
        path.append(w.copy())
    return np.array(path)


def loss(w, use):
    return np.mean((model(np.atleast_1d(w)[:, None], x[use])[0] - y[use])**2, axis=1)


# --- data: x sorted from easy to hard ------------------------------------
x = (np.arange(N) + rng.random(N)) / N * LONGEST_X
y = model(TRUE, x)[0] + rng.normal(0, 0.15, N)
shuffled = rng.permutation(N)

# --- compute ------------------------------------------------------------
path = train([START], ORDER)[:, 0]
starts = np.linspace(0.3, 6, 22)
found = {order: abs(train(starts, order)[-1] - TRUE) < 0.1 for order in ORDERS}
use = training_set(ORDER, SHOW_STEP)
w_now = path[SHOW_STEP]

# --- draw ---------------------------------------------------------------
fig, (a, b, c) = plt.subplots(3, 1, figsize=(8.5, 8.5), height_ratios=[1, 1.2, 1], layout="constrained")
grid = np.linspace(0, LONGEST_X, 500)
later = np.setdiff1d(np.arange(N), use)
a.plot(grid, model(TRUE, grid)[0], "--", color="0.5", lw=1.2, label="truth")
a.plot(grid, model(w_now, grid)[0], "C0", label="model now")
a.plot(x[later], y[later], "o", ms=3, color="0.7", label="not used now")
a.plot(x[use], y[use], "o", ms=4.5, color="C2", label="in the training set now")
a.set(title=f"{ORDER}, step {SHOW_STEP}: {len(use)} of {N} examples in use", xlabel="input x (easy → hard)",
      ylabel="y")
a.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))

w_grid = np.linspace(0.1, 6.2, 500)
if PROBLEM == "frequency":   # the loss is about 1 - sin(u)/u with u = (w - truth) * largest x
    half_width = 4.49 / x[use].max()
    b.axvspan(max(0.1, TRUE - half_width), min(6.2, TRUE + half_width), color="C2", alpha=0.12,
              label="valley ± 4.49 / X")
b.plot(w_grid, loss(w_grid, np.arange(N)), color="0.55", lw=1.2, label="loss on all data")
b.plot(w_grid, loss(w_grid, use), "C0", label="loss on the current set")
b.plot(w_now, loss(w_now, use), "ko", ms=9)
b.axvline(START, color="k", ls=":", lw=1)
b.axvline(TRUE, color="0.5", ls="--", lw=1)
b.set(title="what gradient descent sees right now (dotted line: start)", xlabel=f"{PROBLEM} w", ylabel="loss",
      ylim=(0, None))
b.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))

for row, order in enumerate(ORDERS):
    colors = [f"C{[0, 1, 6, 7][row]}" if ok else "0.88" for ok in found[order]]
    c.scatter(starts, np.full(len(starts), -row), marker="s", s=90, c=colors)
c.set(title="does a run from this starting guess find the truth? (coloured = yes)", xlabel="starting guess",
      yticks=-np.arange(4), yticklabels=[f"{o}: {found[o].mean():.0%}" for o in ORDERS], ylim=(-3.6, 0.6))
c.grid(False)

print(f"{ORDER}: start {START}, step {SHOW_STEP} at {w_now:.2f}, end at {path[-1]:.2f} (truth {TRUE:.0f})")
print("share of starting guesses that find the truth:")
for order in ORDERS:
    print(f"  {order:<29}{found[order].mean():.0%}")
plt.show()
