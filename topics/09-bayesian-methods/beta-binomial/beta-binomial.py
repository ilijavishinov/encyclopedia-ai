"""Beta-Binomial: learning the bias of a coin.

Starts from a Beta prior over the probability of heads, updates it by counting heads and tails,
and follows the 95% credible interval as more flips arrive.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta

# --- knobs (same as on the page) ---------------------------------------
TRUE_THETA = 0.7   # true probability of heads, hidden from the learner
A = 1.0            # prior pseudo-heads, 0.2 to 60 (A = B = 1 is the uniform prior)
B = 1.0            # prior pseudo-tails, 0.2 to 60
FLIPS = 50         # flips shown in the upper plot
LAST = 1000        # the lower plot goes on to this many flips
SEED = 1

rng = np.random.default_rng(SEED)
heads_up = rng.random(max(FLIPS, LAST)) < TRUE_THETA

# --- update -------------------------------------------------------------
n = np.arange(len(heads_up) + 1)                    # 0, 1, 2, ... flips seen
heads = np.r_[0, np.cumsum(heads_up)]
tails = n - heads
a, b = A + heads, B + tails                         # this line is the whole of Bayesian updating here
mean = a / (a + b)
low, high = beta.ppf(0.025, a, b), beta.ppf(0.975, a, b)
h, t = heads[FLIPS], tails[FLIPS]

# --- check the shortcut: prior times likelihood, normalised on a grid ------
# (rough if A or B is below 1 and few flips are seen: the curve is infinite at the edge)
theta = np.linspace(0.0005, 0.9995, 1000)
log_product = (A + h - 1) * np.log(theta) + (B + t - 1) * np.log(1 - theta)
product = np.exp(log_product - log_product.max())   # subtract the maximum first, or it underflows
grid_mean = (theta * product).sum() / product.sum()

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7), height_ratios=[1.3, 1], layout="constrained")
posterior = beta.pdf(theta, a[FLIPS], b[FLIPS])
top.plot(theta, beta.pdf(theta, A, B), "--", color="0.4", label=f"prior Beta({A:g}, {B:g})")
if FLIPS:
    log_lik = h * np.log(theta) + t * np.log(1 - theta)
    top.plot(theta, 0.9 * posterior.max() * np.exp(log_lik - log_lik.max()), ":", color="C1", lw=2,
             label="likelihood θ^h (1-θ)^t (rescaled)")
top.plot(theta, posterior, color="C0", lw=2.5, label=f"posterior Beta({a[FLIPS]:g}, {b[FLIPS]:g})")
inside = (theta >= low[FLIPS]) & (theta <= high[FLIPS])
top.fill_between(theta[inside], posterior[inside], color="C0", alpha=0.2, label="95% credible interval")
top.axvline(TRUE_THETA, color="C2", label="true θ")
top.set(title=f"after {FLIPS} flips: {h} heads, {t} tails", xlabel="θ", ylabel="density", xlim=(0, 1),
        ylim=(0, 1.1 * max(3, min(60, posterior.max()))))
top.legend(loc="upper left" if TRUE_THETA > 0.5 else "upper right")

bottom.fill_between(n, low, high, color="C0", alpha=0.2, label="95% credible interval")
bottom.plot(n, mean, color="C0", lw=2, label="posterior mean")
bottom.plot(n[1:], heads[1:] / n[1:], ":", color="C1", lw=1.6, label="MLE h/n")
bottom.axhline(TRUE_THETA, color="C2", lw=1.2, label="true θ")
bottom.axvline(FLIPS, color="0.6", lw=1, ls="--")
bottom.set(title="the same coin, flip by flip", xlabel="number of flips (log scale)", ylabel="θ",
           ylim=(-0.02, 1.02))
bottom.set_xscale("symlog", linthresh=1)
bottom.set(xlim=(0, len(heads_up)), xticks=[0, 1, 10, 100, 1000], xticklabels=["0", "1", "10", "100", "1000"])
bottom.legend(loc="lower right", ncols=2)

print(f"flips (H / T)    {FLIPS} ({h} / {t})")
print(f"MLE h/n          {h / FLIPS:.3f}" if FLIPS else "MLE h/n          undefined without flips")
print(f"posterior mean   {mean[FLIPS]:.3f}   (prior x likelihood on a grid: {grid_mean:.3f})")
print(f"95% CI           [{low[FLIPS]:.3f}, {high[FLIPS]:.3f}]")
print(f"P(next = H)      {mean[FLIPS]:.3f}")
print("CI width         "
      + ", ".join(f"{high[k] - low[k]:.3f} at n = {k}" for k in (10, 100, 1000) if k < len(n)))
plt.show()
