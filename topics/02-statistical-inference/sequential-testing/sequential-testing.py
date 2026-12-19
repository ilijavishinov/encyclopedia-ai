"""Sequential testing: peeking, group sequential boundaries and Wald's SPRT.

Watches experiments as data arrive, stops them by the chosen rule, and computes the
error rate of repeated looks exactly, by following the distribution of the running sum.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
RULE = "peeking"     # "peeking" (1.96 at every look), "Pocock", "O'Brien-Fleming" or "SPRT"
EFFECT = 0.0         # true mean of the observations (noise sd 1); 0 = nothing to find
LOOKS = 20           # number of looks at the data (the SPRT looks after every observation)
SEED = 1
N_MAX = 400          # planned sample size of the fixed and group sequential designs
DESIGN_EFFECT = 0.15 # effect the SPRT is designed for
ALPHA, BETA = 0.025, 0.15    # error rates of the one-sided SPRT
EXPERIMENTS = 3000


def boundary(rule, c, looks):
    """Limits for |running sum| after each look, if every look adds one unit of variance."""
    k = np.arange(1, looks + 1)
    return c * np.sqrt(np.full(looks, looks) if rule == "O'Brien-Fleming" else k)


def crossing_probability(limits, drift=0.0, points=201):
    """Chance that the running sum ever leaves ±limits (Armitage, McPherson & Rowe, 1969).

    Keeps the density of all walks still inside, and adds one normal step per look.
    """
    density = None
    for limit in limits:
        grid, step = np.linspace(-limit, limit, points, retstep=True)
        weights = np.r_[1, np.tile([4, 2], points // 2 - 1), 4, 1] * step / 3    # Simpson's rule
        if density is None:
            density = norm.pdf(grid - drift)
        else:
            density = norm.pdf(grid[:, None] - old_grid - drift) @ (density * old_weights)
        old_grid, old_weights = grid, weights
    return 1 - density @ weights


def critical_value(rule, looks):
    """The constant that makes the total false-alarm rate of all looks together 5%."""
    if rule == "peeking":
        return 1.96
    return brentq(lambda c: crossing_probability(boundary(rule, c, looks)) - 0.05, 1.5, 4)


def run_group_sequential(rng):
    """Returns the running sums, the observation at which each experiment stops, and whether it rejects."""
    sums = (EFFECT + rng.normal(size=(EXPERIMENTS, N_MAX))).cumsum(1)
    every = N_MAX // LOOKS
    limits = boundary(RULE, critical_value(RULE, LOOKS), LOOKS) * np.sqrt(every)
    crossed = np.abs(sums[:, every - 1::every]) >= limits
    found = crossed.any(1)
    stop = np.where(found, (crossed.argmax(1) + 1) * every, N_MAX)
    return sums, stop, found


# Wald's limits for the log-likelihood ratio, rewritten as two sloping lines for the running sum
UPPER = np.log((1 - BETA) / ALPHA) / DESIGN_EFFECT
LOWER = np.log(BETA / (1 - ALPHA)) / DESIGN_EFFECT


def run_sprt(rng, longest=2000):
    sums = (EFFECT + rng.normal(size=(EXPERIMENTS, longest))).cumsum(1)
    height = sums - np.arange(1, longest + 1) * DESIGN_EFFECT / 2
    outside = (height >= UPPER) | (height <= LOWER)
    stop = np.where(outside.any(1), outside.argmax(1) + 1, longest)
    found = height[np.arange(EXPERIMENTS), stop - 1] >= UPPER
    return sums, stop, found


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
sums, stop, found = run_sprt(rng) if RULE == "SPRT" else run_group_sequential(rng)
many_looks = np.array([1, 2, 5, 10, 20, 40, 80])
false_alarms = [crossing_probability(boundary("peeking", 1.96, k)) for k in many_looks]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["walks", "walks"], ["stop", "looks"]], figsize=(9, 7.5),
                             height_ratios=[1.5, 1], layout="constrained")
for i in range(40):
    color = "C7" if found[i] else "C0" if RULE == "SPRT" else "0.75"
    ax["walks"].plot(np.r_[0, sums[i, :stop[i]]], color=color, lw=0.9, alpha=0.8)
    if found[i]:
        ax["walks"].plot(stop[i], sums[i, stop[i] - 1], "o", color=color, ms=4)
right = 800 if RULE == "SPRT" else N_MAX
if RULE == "SPRT":
    n = np.array([0, right])
    ax["walks"].plot(n, UPPER + n * DESIGN_EFFECT / 2, "k", label="stop: effect")
    ax["walks"].plot(n, LOWER + n * DESIGN_EFFECT / 2, "k--", label="stop: no effect")
else:
    n = np.arange(1, LOOKS + 1) * N_MAX / LOOKS
    limits = boundary(RULE, critical_value(RULE, LOOKS), LOOKS) * np.sqrt(N_MAX / LOOKS)
    ax["walks"].plot(n, limits, "k.--", label=f"boundary, {LOOKS} looks")
    ax["walks"].plot(n, -limits, "k.--")
ax["walks"].set(title=f"{RULE}: 40 experiments, true effect {EFFECT} (red = declared a discovery)",
                xlabel="observations so far", ylabel="running sum", xlim=(0, right))
ax["walks"].legend(loc="upper left")

ax["stop"].hist([stop[found], stop[~found]], bins=25, stacked=True, color=["C7", "C0" if RULE == "SPRT" else "0.75"])
ax["stop"].axvline(stop.mean(), color="k", ls="--", label=f"average {stop.mean():.0f}")
ax["stop"].set(title="when the experiments stop", xlabel="observations", ylabel="experiments")
ax["stop"].legend()
ax["looks"].plot(many_looks, false_alarms, "C3o-", label="peeking with 1.96")
ax["looks"].axhline(0.05, color="C2", lw=2, label="proper boundary")
ax["looks"].set(title="false alarms, computed exactly", xscale="log", xlabel="number of looks", ylim=(0, 0.42))
ax["looks"].set_xticks(many_looks, many_looks)
ax["looks"].minorticks_off()
ax["looks"].legend()

print(f"{RULE}, true effect {EFFECT}")
print(f"{'power' if EFFECT else 'false discoveries':<24}{found.mean():.1%}")
if RULE != "SPRT":
    c = critical_value(RULE, LOOKS)
    exact = crossing_probability(boundary(RULE, c, LOOKS), EFFECT * np.sqrt(N_MAX / LOOKS))
    print(f"{'  exact':<24}{exact:.1%}   (critical constant {c:.3f})")
print(f"{'one look at n = 400':<24}{crossing_probability([1.96], EFFECT * np.sqrt(N_MAX)):.1%}")
print(f"{'average sample size':<24}{stop.mean():.0f}   longest {stop.max()}")
if EFFECT:
    estimates = sums[np.arange(EXPERIMENTS), stop - 1] / stop
    print(f"{'average estimate':<24}{estimates[found].mean():.3f} if stopped for an effect")
plt.show()
