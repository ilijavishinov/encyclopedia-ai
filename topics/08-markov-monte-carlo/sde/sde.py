"""Stochastic differential equations: drift plus a random kick at every instant.

Simulates many paths with the Euler-Maruyama method, compares their
distribution with the exact one, and measures how the error depends on the step.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --- knobs (same as on the page) ---------------------------------------
MODEL = "price"       # price (geometric Brownian motion), spring (Ornstein-Uhlenbeck), drift, valleys
DRIFT = 0.1           # growth rate, pull, drift or valley steepness (page defaults: 0.1, 1.5, 0.3, 1.5)
NOISE = 0.6           # sigma (page defaults: 0.6, 0.8, 0.6, 0.7)
STEP = 1 / 32         # time step, a power of 1/2 down to 1/128
TIME = 4.0            # time at which the distribution is shown (up to 4)
PATHS = 5000
SEED = 1

END, FINEST = 4, 1 / 128
p, s = DRIFT, NOISE
MODELS = {            # start, drift a(x), noise strength b(x)
    "price": (1.0, lambda x: p * x, lambda x: s * x),
    "spring": (3.0, lambda x: p * (1 - x), lambda x: np.full_like(x, s)),
    "drift": (0.0, lambda x: np.full_like(x, p), lambda x: np.full_like(x, s)),
    "valleys": (0.0, lambda x: p * (x - x**3), lambda x: np.full_like(x, s)),
}


def exact_distribution(t):
    """The exact law of X at time t, or None if there is no formula."""
    if MODEL == "price":                              # log X is normal with drift p - s²/2 (Ito's lemma)
        return stats.lognorm(s=s * np.sqrt(t), scale=np.exp((p - s**2 / 2) * t))
    if MODEL == "spring":
        return stats.norm(1 + 2 * np.exp(-p * t), s * np.sqrt((1 - np.exp(-2 * p * t)) / (2 * p)))
    if MODEL == "drift":
        return stats.norm(p * t, s * np.sqrt(t))
    return None


def euler_maruyama(start, a, b, dW, dt):
    """One row per path: x <- x + a(x) dt + b(x) dW."""
    x = np.full((len(dW), dW.shape[1] + 1), start)
    for k in range(dW.shape[1]):
        x[:, k + 1] = x[:, k] + a(x[:, k]) * dt + b(x[:, k]) * dW[:, k]
    return x


def coarsen(dW, factor):
    """Kicks of a path seen with a step that is `factor` times longer: neighbouring kicks add up."""
    return dW.reshape(len(dW), -1, factor).sum(axis=2)


# --- simulate ------------------------------------------------------------
rng = np.random.default_rng(SEED)
fine = rng.normal(0, np.sqrt(FINEST), (PATHS, round(END / FINEST)))       # Brownian kicks, variance = time
start, a, b = MODELS[MODEL]
x = euler_maruyama(start, a, b, coarsen(fine, round(STEP / FINEST)), STEP)
grid = np.arange(x.shape[1]) * STEP
at_time = np.array([np.interp(TIME, grid, path) for path in x])

# --- error against step size, always on the price model, at time 1 ---------
mu, sigma = (p, s) if MODEL == "price" else (0.1, 0.6)
one = fine[:, :round(1 / FINEST)]
truth = np.exp((mu - sigma**2 / 2) + sigma * one.sum(axis=1))             # exact answer for the same kicks
steps = 2.0**-np.arange(1, 8)
error = {"Euler-Maruyama": [], "Milstein": []}
for dt in steps:
    kicks = coarsen(one, round(dt / FINEST))
    y = np.ones(PATHS)
    z = np.ones(PATHS)
    for dW in kicks.T:
        y = y + mu * y * dt + sigma * y * dW
        z = z + mu * z * dt + sigma * z * dW + 0.5 * sigma**2 * z * (dW**2 - dt)     # one extra Ito term
    error["Euler-Maruyama"].append(np.abs(y - truth).mean())
    error["Milstein"].append(np.abs(z - truth).mean())

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["paths", "paths"], ["law", "error"]], figsize=(9, 7), layout="constrained")
low, high = {"price": (0, 5), "spring": (-1.5, 4), "drift": (-4, 5), "valleys": (-2.2, 2.2)}[MODEL]
ax["paths"].plot(grid, x[:40].T, color="C0", lw=0.7, alpha=0.5)
ax["paths"].plot(grid, x[0], color="C1", lw=2, label="one path")
t = np.linspace(0.01, END, 200)
if exact_distribution(1.0):
    laws = [exact_distribution(u) for u in t]
    ax["paths"].plot(t, [law.mean() for law in laws], "k--", label="exact mean")
    ax["paths"].plot(t, [law.median() for law in laws], "k", lw=1.2, label="exact median (typical path)")
ax["paths"].axvline(TIME, color="C2", lw=2)
ax["paths"].set(title=f"40 of {PATHS} paths, step {STEP:g}", xlabel="time t", ylabel="X", xlim=(0, END),
                ylim=(low, high))
ax["paths"].legend(loc="upper left")

ax["law"].hist(at_time, bins=np.linspace(low, high, 61), density=True, color="C2", alpha=0.7,
               label="simulated")
v = np.linspace(low + 1e-6, high, 400)
law = exact_distribution(TIME)
if law:
    ax["law"].plot(v, law.pdf(v), "k", label="exact")
else:                                                                     # long-run density exp(-2U/s²)
    density = np.exp(2 * p * (v**2 / 2 - v**4 / 4) / s**2)
    ax["law"].plot(v, density / (density.sum() * (v[1] - v[0])), "k", label="long-run density")
ax["law"].set(title=f"distribution at t = {TIME:g}", xlabel="X", ylabel="density")
ax["law"].legend()

for (name, e), color, slope in zip(error.items(), ["C1", "C6"], [0.5, 1]):
    ax["error"].loglog(steps, e, "o-", color=color, label=name)
    ax["error"].loglog(steps, e[3] * (steps / steps[3])**slope, "--", color="0.6", lw=1)
ax["error"].set(title="path error, price model (dashed: slopes ½, 1)", xlabel="step size",
                ylabel="mean |error| at t = 1")
ax["error"].legend()

print(f"{'at t = ' + format(TIME, 'g'):<12}simulated   exact")
simulated = {"mean": at_time.mean(), "median": np.median(at_time), "sd": at_time.std()}
exact = {"mean": law.mean(), "median": law.median(), "sd": law.std()} if law else {}
for name, value in simulated.items():
    print(f"{name:<12}{value:<12.3f}" + (f"{exact[name]:.3f}" if law else "-"))
for name, e in error.items():
    print(f"halving the step divides the {name} error by {(e[0] / e[-1])**(1 / (len(e) - 1)):.2f}")
plt.show()
