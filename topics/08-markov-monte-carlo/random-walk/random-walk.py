"""Random walks & Brownian motion.

Lets many walkers take random steps and shows that their spread grows like the square
root of time, that the end points follow a normal curve, and that long streaks are common.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
WALKERS = 150
STEP_KIND = "pm"   # pm (coin flip: +1 or -1) or gauss (normal with variance 1)
DRIFT = 0.0        # added to every step (mu)
DIMENSIONS = 1     # 1: position over time, 2: paths in the plane (6 walkers are drawn)
STEPS = 400
SEED = 14


def walk(rng):
    """Position = running sum of independent steps. Shape: walkers x time x 2 coordinates."""
    shape = (WALKERS, STEPS, 2)
    steps = rng.choice([-1.0, 1.0], shape) if STEP_KIND == "pm" else rng.normal(size=shape)
    start = np.zeros((WALKERS, 1, 2))
    return np.concatenate([start, np.cumsum(steps + DRIFT, axis=1)], axis=1)


def bin_edges(half_width):
    """A coin-flip walk only reaches every second integer, so the bars must be an even number wide."""
    if STEP_KIND == "gauss":
        return np.linspace(-half_width, half_width, 31)
    width = 2 * int(np.ceil(half_width / 30))
    first = -int(np.ceil(half_width))
    first -= (first - STEPS) % 2 == 0      # edges between two reachable positions, never on one
    return np.arange(first, half_width + width, width)


# --- compute ------------------------------------------------------------
paths = walk(np.random.default_rng(SEED))
x = paths[:, :, 0]
t = np.arange(STEPS + 1)
mean, sd = DRIFT * t, np.sqrt(t)             # theory: means add up, variances add up
end = x[:, -1]
above = (x[:, 1:] > 0).mean(1)               # share of time each walker spends above zero
streaks = np.mean((above > 0.8) | (above < 0.2))
edges = bin_edges(max(10, 4 * np.sqrt(STEPS))) + mean[-1]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["paths", "paths"], ["end", "above"]], figsize=(9, 7.5), height_ratios=[1.6, 1],
                             layout="constrained")
if DIMENSIONS == 1:
    for i, path in enumerate(x):
        ax["paths"].plot(t, path, color=f"C{i % 6}", lw=1, alpha=0.35 if WALKERS > 20 else 0.9)
    for k in (-2, -1, 1, 2):
        ax["paths"].plot(t, mean + k * sd, "k--", lw=1.2,
                         label="nμ ± √n and nμ ± 2√n" if k == 1 else None)
    ax["paths"].plot(t, mean, "k", lw=2, label="mean nμ")
    ax["paths"].set(title=f"{WALKERS} walkers", xlabel="step n", ylabel="position", xlim=(0, STEPS))
    ax["paths"].legend(loc="upper left")
else:
    for i, path in enumerate(paths[:6]):
        ax["paths"].plot(*path.T, color=f"C{i}", lw=1.1)
        ax["paths"].plot(*path[-1], "o", color=f"C{i}")
    ax["paths"].plot(0, 0, "ko", label="start")
    ax["paths"].set(title="walks in the plane", xlabel="x", ylabel="y")
    ax["paths"].set_aspect("equal", adjustable="datalim")
    ax["paths"].legend()

g = np.linspace(edges[0], edges[-1], 300)
ax["end"].hist(end, edges, density=True, label="walkers")
bell = np.exp(-((g - mean[-1]) / sd[-1]) ** 2 / 2) / (sd[-1] * np.sqrt(2 * np.pi))
ax["end"].plot(g, bell, color="C1", lw=2.2, label="N(nμ, n)")
ax["end"].set(title=f"positions after {STEPS} steps", xlabel="position" if DIMENSIONS == 1 else "x")
ax["end"].legend(loc="upper left")

ax["above"].hist(above, np.linspace(0, 1, 11), density=True, color="C2", label="walkers")
if DRIFT == 0:
    share = np.linspace(0.004, 0.996, 300)
    arcsine = 1 / (np.pi * np.sqrt(share * (1 - share)))
    ax["above"].plot(share, arcsine, color="C1", lw=2.2, label="arcsine law")
ax["above"].set(title="share of time spent above zero", xlabel="share", xlim=(0, 1))
ax["above"].legend(loc="upper center")

print(f"steps n                              {STEPS}")
print(f"mean position                        {end.mean():.2f}   theory {mean[-1]:.2f}")
print(f"sd of positions                      {end.std():.2f}   theory {sd[-1]:.2f}")
print(f"inside ± √n, ± 2√n                   {np.mean(abs(end - mean[-1]) <= sd[-1]):.0%}, "
      f"{np.mean(abs(end - mean[-1]) <= 2 * sd[-1]):.0%}")
print(f"above zero >80% or <20% of the time  {streaks:.0%}")
plt.show()
