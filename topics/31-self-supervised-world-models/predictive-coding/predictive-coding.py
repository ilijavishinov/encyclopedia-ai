"""Predictive coding: perception as a balance of two prediction errors (Bogacz's example).

How big is a piece of food, given how much light it reflects? A belief moves until
the error against the senses and the error against the expectation cancel. With
many trials, the same errors also teach the circuit what to expect.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
INPUT = 2.0               # sensory input u (light intensity), 0.5 to 12
SENSORY_VARIANCE = 1.0    # noise of the senses, 0.1 (precise) to 4 (noisy)
PRIOR_MEAN = 3.0          # expected food size, 1 to 5
PRIOR_VARIANCE = 1.0      # uncertainty of that expectation, 0.1 to 4
TRIALS = 300              # pieces of food seen while learning the prior
SEED = 2


def g(size):
    """The generative model: light intensity grows with the square of the food's size."""
    return size**2


def free_energy(belief):
    """Both squared errors, each divided by its variance, plus a term for the variances."""
    return ((belief - PRIOR_MEAN)**2 / (2 * PRIOR_VARIANCE) + (INPUT - g(belief))**2 / (2 * SENSORY_VARIANCE)
            + 0.5 * np.log(PRIOR_VARIANCE * SENSORY_VARIANCE))


def infer(u, prior_mean, prior_variance, duration=1.0):
    """The belief starts at the prior mean and follows the two errors. Returns (time, belief, errors) rows."""
    belief, t, rows = prior_mean, 0.0, []
    while True:
        prior_error = (belief - prior_mean) / prior_variance
        sensory_error = (u - g(belief)) / SENSORY_VARIANCE
        rows.append((t, belief, prior_error, sensory_error))
        if t >= duration - 1e-9:
            return np.array(rows)
        dt = min(0.002, SENSORY_VARIANCE / (4 * max(u, g(belief), 1)))     # small enough not to overshoot
        belief += dt * (sensory_error * 2 * belief - prior_error)          # 2 * belief is the slope of g
        t += dt


# --- one act of perception ----------------------------------------------
time, belief, prior_error, sensory_error = infer(INPUT, PRIOR_MEAN, PRIOR_VARIANCE).T

# the exact answer, by Bayes' rule on a grid
size = np.linspace(-1, 6, 7001)
step = size[1] - size[0]
prior = np.exp(-(size - PRIOR_MEAN)**2 / (2 * PRIOR_VARIANCE)) / np.sqrt(2 * np.pi * PRIOR_VARIANCE)
likelihood = np.exp(-(INPUT - g(size))**2 / (2 * SENSORY_VARIANCE))
posterior = prior * likelihood / ((prior * likelihood).sum() * step)

# --- learning the prior: food of size about 4 (spread 0.5) arrives ------
rng = np.random.default_rng(SEED)
mean, variance = PRIOR_MEAN, PRIOR_VARIANCE
learned = [(mean, variance)]
for _ in range(TRIALS):
    u = g(rng.normal(4, 0.5)) + rng.normal(0, np.sqrt(SENSORY_VARIANCE))
    error = infer(u, mean, variance, duration=2)[-1, 2]      # the prior error that is left after perception
    mean = np.clip(mean + 0.05 * error, 0.5, 5)                                     # expect what you saw
    variance = np.clip(variance + 0.01 * (error**2 - 1 / variance), 0.1, 4)         # and how much it varies
    learned.append((mean, variance))
learned = np.array(learned)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["density", "density"], ["activity", "energy"], ["mean", "variance"]],
                             figsize=(9, 9), height_ratios=[1.2, 1, 0.8], layout="constrained")
top = 1.15 * max(posterior.max(), prior.max())
ax["density"].fill_between(size, posterior, alpha=0.25)
ax["density"].plot(size, posterior, label="exact posterior p(v | u)")
ax["density"].plot(size, prior, "C1--", label="prior p(v)")
ax["density"].plot(size, 0.85 * top * likelihood, "C2", label="likelihood p(u | v), rescaled")
ax["density"].axvline(belief[-1], color="k", label="the circuit's final belief")
ax["density"].axvline(belief[0], color="k", lw=1, ls=":", label="its first belief (prior mean)")
ax["density"].set(title="one act of perception", xlabel="hidden cause v (food size)",
                  ylabel="density", ylim=(0, top))
ax["density"].legend(loc="upper right")
for values, name, color in [(belief, "belief", "C0"), (prior_error, "prior error", "C1"),
                            (sensory_error, "sensory error", "C2")]:
    ax["activity"].plot(time, values, color=color, label=name)
ax["activity"].set(title="activity of the neurons", xlabel="time")
ax["activity"].legend()
ax["energy"].plot(time, free_energy(belief), color="C6")
ax["energy"].set(title="free energy goes down", xlabel="time")
for key, k, truth in [("mean", 0, 4), ("variance", 1, 0.25)]:
    ax[key].plot(learned[:, k], color="C1")
    ax[key].axhline(truth, color="k", lw=1, ls="--", label=f"the food's true value, {truth}")
    ax[key].set(title=f"learned prior {key}", xlabel="trial", ylim=(0, None))
ax["mean"].legend(loc="lower right")
ax["variance"].legend(loc="upper right")

print(f"belief              {belief[0]:.3f} -> {belief[-1]:.3f}")
print(f"prior error         {prior_error[-1]:.3f}")
push = sensory_error[-1] * 2 * belief[-1]
print(f"sensory error       {sensory_error[-1]:.3f}   (times the slope of g: {push:.3f})")
print(f"free energy         {free_energy(belief[0]):.3f} -> {free_energy(belief[-1]):.3f}")
print(f"posterior mode      {size[posterior.argmax()]:.3f}   (what the circuit finds)")
print(f"posterior mean      {(size * posterior).sum() * step:.3f}   (what it does not)")
print(f"after {TRIALS} trials    prior mean {mean:.2f}, prior variance {variance:.2f}")
plt.show()
