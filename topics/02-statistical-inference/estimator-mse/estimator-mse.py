"""Bias, variance and mean squared error of estimators.

Repeats a study thousands of times, splits the average squared error of an
estimator into bias squared plus variance, and tunes the estimator to see the trade.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SCENARIO = "variance"  # variance (which divisor?), mean (shrink toward 0?), proportion (add pseudo-counts?)
KNOB = -1.0       # variance: divisor minus n; mean: shrink factor; proportion: pseudo-count
N = 5             # sample size
TRUE_MEAN = 0.5   # used by "mean"
TRUE_P = 0.3      # used by "proportion"
DATASETS = 4000
SEED = 1


# --- exact bias and variance of each estimator ---------------------------
def bias(truth, knob):
    if SCENARIO == "variance":        # sum of squares / (n + knob)
        return truth * ((N - 1) / (N + knob) - 1)
    if SCENARIO == "mean":            # knob * sample mean, noise sd 1
        return (knob - 1) * truth
    return knob * (1 - 2 * truth) / (N + 2 * knob)   # (successes + knob) / (n + 2 knob)


def variance(truth, knob):
    if SCENARIO == "variance":
        return 2 * truth**2 * (N - 1) / (N + knob) ** 2
    if SCENARIO == "mean":
        return knob**2 / N + 0 * truth
    return N * truth * (1 - truth) / (N + 2 * knob) ** 2


def mse(truth, knob):
    return bias(truth, knob) ** 2 + variance(truth, knob)


def simulate(truth, knob, rng):
    """One estimate per simulated dataset."""
    if SCENARIO == "variance":
        x = rng.normal(0, np.sqrt(truth), (DATASETS, N))
        return ((x - x.mean(1, keepdims=True)) ** 2).sum(1) / (N + knob)
    if SCENARIO == "mean":
        return knob * rng.normal(truth, 1, (DATASETS, N)).mean(1)
    return (rng.binomial(N, truth, DATASETS) + knob) / (N + 2 * knob)


# --- compute ------------------------------------------------------------
truth, unbiased, knobs, truths, knob_name, truth_name = {
    "variance": (1.0, -1.0, np.linspace(-2, 6, 400), np.linspace(0.05, 2, 200), "divisor - n",
                 "true variance"),
    "mean": (TRUE_MEAN, 1.0, np.linspace(0, 1.2, 400), np.linspace(-3, 3, 200), "shrink factor", "true mean"),
    "proportion": (TRUE_P, 0.0, np.linspace(0, 10, 400), np.linspace(0, 1, 200), "pseudo-count",
                   "true proportion"),
}[SCENARIO]
estimates = simulate(truth, KNOB, np.random.default_rng(SEED))
best = knobs[np.argmin(mse(truth, knobs))]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["hist", "hist"], ["knob", "truth"]], figsize=(9, 6.5), layout="constrained")
center, sd = estimates.mean(), estimates.std()
ax["hist"].hist(estimates, 60, color="C0")
height = ax["hist"].get_ylim()[1]
ax["hist"].axvline(truth, color="C7", lw=2, label="truth")
ax["hist"].axvline(center, color="k", ls="--", label="average estimate (their distance = bias)")
ax["hist"].plot([center - sd, center + sd], [height, height], color="C3", lw=4, label="± 1 sd")
ax["hist"].set(title=f"{DATASETS} repeated estimates", xlabel="estimate", ylabel="datasets")
ax["hist"].legend(loc="upper right")

ax["knob"].plot(knobs, bias(truth, knobs) ** 2, color="C1", label="bias²")
ax["knob"].plot(knobs, variance(truth, knobs) * np.ones_like(knobs), color="C3", label="variance")
ax["knob"].plot(knobs, mse(truth, knobs), color="C2", lw=2.5, label="MSE = sum")
ax["knob"].axvline(unbiased, color="0.6", ls=":", label="unbiased choice")
ax["knob"].plot(KNOB, mse(truth, KNOB), "o", color="C2", ms=8)
ax["knob"].set(title="error at this truth", xlabel=knob_name, ylabel="squared error",
               ylim=(0, min(mse(truth, knobs).max(), 3 * max(mse(truth, unbiased), mse(truth, KNOB))) * 1.05))
ax["knob"].legend()

ax["truth"].plot(truths, mse(truths, unbiased), "k--", lw=1.3, label="unbiased estimator")
ax["truth"].plot(truths, mse(truths, KNOB), color="C2", lw=2.5, label="your knob setting")
ax["truth"].plot(truth, mse(truth, KNOB), "o", color="C2", ms=8)
ax["truth"].set(title="the same recipe if the truth were different", xlabel=truth_name, ylabel="MSE",
                ylim=(0, min(mse(truths, KNOB).max(), 4 * mse(truths, unbiased).max()) * 1.1))
ax["truth"].legend()

print(f"bias              {bias(truth, KNOB):.4f}")
print(f"variance          {variance(truth, KNOB):.4f}")
print(f"MSE exact         {mse(truth, KNOB):.4f}")
print(f"MSE simulated     {np.mean((estimates - truth) ** 2):.4f}")
print(f"MSE unbiased      {mse(truth, unbiased):.4f}")
print(f"best setting here {best:.2f} (MSE {mse(truth, best):.4f})")
plt.show()
