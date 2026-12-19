"""Langevin dynamics & SGLD: gradient steps plus noise become a sampler.

Samples the two-peaked posterior of Welling & Teh (2011) with four algorithms
that share one update rule, and measures the distance to the exact posterior.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit

# --- knobs (same as on the page) ---------------------------------------
ALGORITHM = "ULA"     # gradient (no noise), ULA (full data), SGLD (mini-batches), MALA (accept/reject)
STEP_SIZE = 0.0032    # epsilon (page: 0.0001 to 0.16)
BATCH = 10            # data points per SGLD step, of 100
STEPS = 6000
WALKERS = 64
SEED = 2
DATA_SEED = 24        # this data set gives a posterior with two separate peaks

# the model: x ~ ½ N(theta1, 2) + ½ N(theta1 + theta2, 2), priors theta1 ~ N(0, 10), theta2 ~ N(0, 1)
data_rng = np.random.default_rng(DATA_SEED)
data = data_rng.integers(0, 2, 100) + data_rng.normal(0, np.sqrt(2), 100)      # truth: theta = (0, 1)


def log_posterior(theta):
    """Log posterior up to a constant, for an array of parameter pairs (..., 2)."""
    a, b = theta[..., :1], theta[..., 1:]
    u = data - a
    v = u - b
    return -a[..., 0]**2 / 20 - b[..., 0]**2 / 2 + np.logaddexp(-u**2 / 4, -v**2 / 4).sum(axis=-1)


def gradient(theta, x):
    """Gradient of the log posterior; x holds the data (or one random batch per walker)."""
    a, b = theta[:, :1], theta[:, 1:]
    u = x - a
    v = u - b
    second = expit((u**2 - v**2) / 4)                       # probability that x belongs to the second bump
    scale = len(data) / x.shape[-1]                         # blow the batch up to the full data size
    g1 = -a[:, 0] / 10 + scale * np.sum((1 - second) * u + second * v, axis=1) / 2
    g2 = -b[:, 0] + scale * np.sum(second * v, axis=1) / 2
    return np.c_[g1, g2]


# --- sample ---------------------------------------------------------------
rng = np.random.default_rng(SEED)
theta = np.c_[rng.uniform(-1, 2, WALKERS), rng.uniform(-2.5, 2.5, WALKERS)]
warm_up = min(1500, round(1.5 / STEP_SIZE))
samples, path, accepted = [], [theta[0]], 0
noise = 0 if ALGORITHM == "gradient" else np.sqrt(STEP_SIZE)
g, lp = gradient(theta, data[None]), log_posterior(theta)
for step in range(STEPS):
    if ALGORITHM == "SGLD":
        g = gradient(theta, data[rng.integers(0, len(data), (WALKERS, BATCH))])
    proposal = theta + STEP_SIZE / 2 * g + noise * rng.normal(size=theta.shape)
    if ALGORITHM == "MALA":                                 # correct the finite step with a Metropolis test
        g_new, lp_new = gradient(proposal, data[None]), log_posterior(proposal)
        forward = np.sum((proposal - theta - STEP_SIZE / 2 * g)**2, axis=1)
        backward = np.sum((theta - proposal - STEP_SIZE / 2 * g_new)**2, axis=1)
        ok = np.log(rng.random(WALKERS)) < lp_new - lp + (forward - backward) / (2 * STEP_SIZE)
        theta = np.where(ok[:, None], proposal, theta)
        g, lp = np.where(ok[:, None], g_new, g), np.where(ok, lp_new, lp)
        accepted += ok.mean() / STEPS
    else:
        lost = np.abs(proposal).sum(axis=1) > 1e3           # thrown far away by too large a step: put it back
        theta = np.where(lost[:, None], [0.0, 1.0], proposal)
        if ALGORITHM != "SGLD":
            g = gradient(theta, data[None])
    path.append(theta[0])
    if step >= warm_up and step % 2 == 0:
        samples.append(theta)
samples = np.concatenate(samples)

# --- exact posterior on a grid, and the distance to it ----------------------
t1, t2 = np.linspace(-1.6, 2.6, 106), np.linspace(-3.2, 3.2, 161)
density = np.array([log_posterior(np.c_[t1, np.full(len(t1), b)]) for b in t2])
density = np.exp(density - density.max())
edges = np.linspace(-3.2, 3.2, 33)
marginal = density.sum(axis=1) / (density.sum() * (t2[1] - t2[0]))
cdf = np.interp(edges, t2, np.r_[0, np.cumsum((marginal[1:] + marginal[:-1]) / 2)] * (t2[1] - t2[0]))
share = np.histogram(samples[:, 1], edges)[0] / len(samples)
distance = (np.abs(share - np.diff(cdf)).sum() + 1 - share.sum()) / 2          # total variation distance

batches = data[rng.integers(0, len(data), (2000, BATCH))]
batch_sd = gradient(np.tile([0.0, 1.0], (2000, 1)), batches).std(axis=0)
ratio = STEP_SIZE / 2 * np.sqrt(np.mean(batch_sd**2)) / np.sqrt(STEP_SIZE)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4.8), layout="constrained")
left.imshow(np.sqrt(density), origin="lower", extent=(-1.6, 2.6, -3.2, 3.2), aspect="auto", cmap="Blues",
            vmax=1.3)
shown = samples[rng.integers(0, len(samples), 2500)]
left.plot(*shown.T, ".", color="C1", ms=2.5, alpha=0.5, label="samples")
left.contour(t1, t2, density, levels=[0.05, 0.3, 0.7], colors="k", linewidths=0.7)
left.plot(*np.array(path[-80:]).T, color="C2", lw=1.2, label="end of one walker's path")
left.grid(False)
left.set(title=f"{ALGORITHM}, step {STEP_SIZE:g}", xlabel="θ₁", ylabel="θ₂", xlim=(-1.6, 2.6),
         ylim=(-3.2, 3.2))
left.legend(loc="upper right")
right.hist(samples[:, 1], bins=np.linspace(-3.2, 3.2, 65), density=True, color="C1", alpha=0.65,
           label="samples")
right.plot(t2, marginal, "k", lw=2, label="exact posterior")
right.set(title=f"θ₂: distance to the exact posterior {distance:.3f}", xlabel="θ₂", ylabel="density",
          ylim=(0, 1.6 * marginal.max()))
right.legend(loc="upper right")

print(f"{ALGORITHM}, step size {STEP_SIZE:g}, {STEPS} steps of {WALKERS} walkers")
print(f"distance to exact posterior    {distance:.3f}")
if ALGORITHM == "SGLD":
    print(f"batch noise / injected noise   {ratio:.2f}")
if ALGORITHM == "MALA":
    print(f"proposals accepted             {accepted:.1%}")
plt.show()
