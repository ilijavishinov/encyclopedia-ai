"""Expectation propagation.

Replaces every factor of a posterior by a Gaussian stand-in and refines the
stand-ins one at a time by matching means and variances. Compared with the
exact posterior, the Laplace approximation and variational inference.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr

# --- knobs (same as on the page) ---------------------------------------
PROBLEM = "win/loss"   # win/loss, higher/lower, clutter
N = 5                  # observations
DAMPING = 0.0          # share of the old stand-in that is kept
SWEEPS = 12
SEED = 7


def log_normal(x, mean, var):
    return -0.5 * (x - mean) ** 2 / var - 0.5 * np.log(2 * np.pi * var)


def make_factors(rng, theta):
    """One row per observation: the log of its exact factor, as a function of theta."""
    if PROBLEM == "win/loss":            # a win says: skill + noise was above the opponent's strength
        strength = rng.normal(0, 2, N)
        won = np.where(TRUE - strength + rng.normal(size=N) > 0, 1, -1)
        return log_ndtr(won[:, None] * (theta - strength[:, None])), strength
    if PROBLEM == "higher/lower":        # hard limits: the factor is 1 on the allowed side, else 0
        limit = rng.normal(0.6, 2.2, N)
        side = np.where(TRUE > limit, 1, -1)
        return np.where(side[:, None] * (theta - limit[:, None]) > 0, 0.0, -1e9), limit
    junk = rng.random(N) < 0.5           # clutter: half the points have nothing to do with theta
    x = np.where(junk, rng.normal(0, 5, N), rng.normal(TRUE, 1, N))[:, None]
    return np.logaddexp(log_normal(x, theta, 1), log_normal(x, 0, 25)) - np.log(2), x[:, 0]


TRUE = 2.0 if PROBLEM == "clutter" else 1.2
PRIOR_VAR = 25.0 if PROBLEM == "clutter" else 9.0
theta = np.linspace(-5, 5, 2001) * np.sqrt(PRIOR_VAR)
step = theta[1] - theta[0]
factors, points = make_factors(np.random.default_rng(SEED), theta)


def normalise(log_p):
    p = np.exp(log_p - log_p.max())
    return p / (p.sum() * step)


def moments(p):
    mean = (p * theta).sum() * step
    return mean, (p * (theta - mean) ** 2).sum() * step


# --- exact, by brute force on the grid ---------------------------------
log_post = log_normal(theta, 0, PRIOR_VAR) + factors.sum(0)
exact = normalise(log_post)

# --- expectation propagation -------------------------------------------
site_tau, site_nu = np.zeros(N), np.zeros(N)          # precision and precision x mean of every stand-in
track, sweep_results = [(0.0, PRIOR_VAR)], []
for sweep in range(SWEEPS):
    for i in range(N):
        tau, nu = 1 / PRIOR_VAR + site_tau.sum(), site_nu.sum()
        cavity_tau, cavity_nu = tau - site_tau[i], nu - site_nu[i]          # 1. take stand-in i out
        if cavity_tau <= 1e-6:
            continue                                                        # not a proper distribution: skip
        cavity = log_normal(theta, cavity_nu / cavity_tau, 1 / cavity_tau)
        tilted = normalise(cavity + factors[i])                             # 2. put the exact factor in
        mean, var = moments(tilted)                                         # 3. match mean and variance
        site_tau[i] = DAMPING * site_tau[i] + (1 - DAMPING) * (1 / var - cavity_tau)
        site_nu[i] = DAMPING * site_nu[i] + (1 - DAMPING) * (mean / var - cavity_nu)
        tau, nu = 1 / PRIOR_VAR + site_tau.sum(), site_nu.sum()
        track.append((nu / tau, 1 / tau))
        if sweep == 0 and i == min(2, N - 1):
            snapshot = i, np.exp(cavity), tilted, (mean, var)
    sweep_results.append(track[-1])
results = {"EP": track[-1]}

# --- two competitors ----------------------------------------------------
if PROBLEM != "higher/lower":                          # both need a smooth, nowhere-zero posterior
    i = log_post.argmax()
    curvature = -(log_post[i + 1] - 2 * log_post[i] + log_post[i - 1]) / step**2
    results["Laplace"] = (theta[i], 1 / curvature)
    z = np.linspace(-4, 4, 81)
    w = np.exp(-z**2 / 2) / np.exp(-z**2 / 2).sum()
    elbo = lambda v: v[1] + w @ np.interp(v[0] + np.exp(v[1]) * z, theta, log_post)
    best = minimize(lambda v: -elbo(v), [theta[i], -0.5], method="Nelder-Mead").x
    results["variational"] = (best[0], np.exp(2 * best[1]))


def kl(mean, var):
    """KL(exact || Gaussian): how badly the Gaussian misses the exact posterior."""
    inside = exact > 1e-14
    return (exact[inside] * (np.log(exact[inside]) - log_normal(theta[inside], mean, var))).sum() * step


# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["post", "post"], ["update", "track"]], figsize=(9, 7), layout="constrained")
m, v = moments(exact)
view = (m - 4.5 * np.sqrt(v), m + 4.5 * np.sqrt(v))
ax["post"].fill_between(theta, exact, alpha=0.2)
ax["post"].plot(theta, exact, "C0", label="exact posterior")
for (name, q), style in zip(results.items(), ["C1-", "C2:", "C6--"]):
    ax["post"].plot(theta, np.exp(log_normal(theta, *q)), style, lw=2.2, label=f"{name}: KL {kl(*q):.3f}")
ax["post"].plot(points, np.zeros(N), "^", color="0.4", clip_on=False, label="observations")
ax["post"].axvline(TRUE, color="k", ls=":", lw=1)
ax["post"].set(title=f"{PROBLEM}, {N} observations", xlabel="theta", ylabel="density", xlim=view, ylim=(0, None))
ax["post"].legend()

i, cavity, tilted, q = snapshot
shape = np.exp(factors[i] - factors[i].max())
ax["update"].plot(theta, shape * tilted.max(), "C2", label=f"exact factor {i + 1} (rescaled)")
ax["update"].plot(theta, cavity, "--", color="0.4", label="cavity: all the others")
ax["update"].fill_between(theta, tilted, alpha=0.3, label="cavity x exact factor")
ax["update"].plot(theta, np.exp(log_normal(theta, *q)), "C1", label="same mean and variance")
ax["update"].set(title="one update in close-up (first sweep)", xlabel="theta", xlim=view)
ax["update"].legend(fontsize=7.5)

means, sds = np.array(track)[:, 0], np.sqrt(np.array(track)[:, 1])
ax["track"].axhspan(m - np.sqrt(v), m + np.sqrt(v), alpha=0.15, label="exact mean ± sd")
ax["track"].plot(means, "C1", label="EP mean ± sd")
ax["track"].plot(np.c_[means - sds, means + sds], "C1--", lw=1)
ax["track"].set(title="convergence", xlabel="factor updates", xlim=(0, 5 * N))
ax["track"].legend()

print(f"exact         {m:.2f} ± {np.sqrt(v):.2f}")
print(f"EP, 1 sweep   {sweep_results[0][0]:.2f} ± {np.sqrt(sweep_results[0][1]):.2f}")
for name, q in results.items():
    print(f"{name:<13} {q[0]:.2f} ± {np.sqrt(q[1]):.2f}   KL(exact || {name}) = {kl(*q):.4f}")
plt.show()
