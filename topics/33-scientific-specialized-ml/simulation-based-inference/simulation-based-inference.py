"""Simulation-based inference: learn to read the causes from the outcome.

A small epidemic simulator produces thousands of outbreaks with known causes. A network
learns to turn an outbreak into a probability distribution over R0 and the infectious time.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln, logsumexp, softmax

# --- knobs (same as on the page) ---------------------------------------
TRUE_R0 = 2.5                   # causes of the observed outbreak: people infected by one case,
TRUE_DAYS = 6.0                 # and the infectious time
SIMULATIONS = 3162              # try 100: too few, the network becomes overconfident
COMPONENTS = 4                  # Gaussians in the network's answer; try 1
SEED = 1
STEPS, BATCH, HIDDEN = 2400, 32, 32
LOW, HIGH = np.array([1.2, 2.0]), np.array([5.0, 12.0])   # prior ranges of R0 and days
WEEKS, TOWN, REPORTED = 10, 2000, 0.1
rng = np.random.default_rng(SEED)


# --- the simulator ------------------------------------------------------
def expected_reports(r0, days, first_cases):
    """SIR epidemic in half-day steps: expected reported cases per week, for many epidemics at once."""
    S, I, out = TOWN - first_cases, first_cases, np.zeros((len(r0), WEEKS))
    for t in range(WEEKS * 14):
        new = np.minimum(S, 0.5 * r0 * S * I / (TOWN * days))
        S, I = S - new, I + new - 0.5 * I / days
        out[:, t // 14] += REPORTED * new
    return out


def simulate(theta):
    first_cases = 10 ** rng.random(len(theta))            # hidden: nobody observes it
    return rng.poisson(expected_reports(theta[:, 0], theta[:, 1], first_cases))


def stretch(theta):
    p = np.clip((theta - LOW) / (HIGH - LOW), 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def unstretch(u):
    return LOW + (HIGH - LOW) / (1 + np.exp(-u))


# --- the network: counts -> mixture of Gaussians -------------------------
def forward(x):
    layers = [(np.sqrt(x) - 2) / 2]
    for i, (W, b) in enumerate(zip(weights, biases)):
        z = layers[-1] @ W + b
        layers.append(z if i == 2 else np.tanh(z))
    return layers


def mixture(out):
    """Split the output: weight, centre, and a triangular inverse width [[a, b], [0, c]] per component."""
    o = out.reshape(len(out), COMPONENTS, 6)
    return softmax(o[..., 0], axis=1), o[..., 1:3], np.exp(np.clip(o[..., 3:5], -4, 5)), o[..., 5]


def log_parts(mix, u):
    w, centre, ac, b = mix
    d = u[:, None] - centre
    z0, z1 = ac[..., 0] * d[..., 0] + b * d[..., 1], ac[..., 1] * d[..., 1]
    return np.log(w + 1e-12) + np.log(ac).sum(-1) - 0.5 * (z0**2 + z1**2), d, z0, z1


def sample(mix, n):
    """n samples (stretched scale) for every row."""
    w, centre, ac, b = mix
    rows = np.arange(len(w))[:, None]
    k = (rng.random((len(w), n, 1)) > np.cumsum(w, 1)[:, None, :-1]).sum(-1)
    z = rng.normal(size=(len(w), n, 2))
    d1 = z[..., 1] / ac[rows, k, 1]
    d0 = (z[..., 0] - b[rows, k] * d1) / ac[rows, k, 0]
    return centre[rows, k] + np.stack([d0, d1], -1)


# --- simulate, then train: maximize log q(theta | x) ---------------------
theta = rng.uniform(LOW, HIGH, (SIMULATIONS, 2))
x, u = simulate(theta), stretch(theta)
sizes = [WEEKS, HIDDEN, HIDDEN, 6 * COMPONENTS]
weights = [rng.normal(0, a**-0.5, (a, b)) for a, b in zip(sizes, sizes[1:])]
biases = [np.zeros(b) for b in sizes[1:]]
biases[2].reshape(COMPONENTS, 6)[:, 1:3] = rng.normal(size=(COMPONENTS, 2))   # start the centres apart
params = weights + biases
m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
for step in range(1, STEPS + 1):
    i = rng.integers(SIMULATIONS, size=BATCH)
    layers = forward(x[i])
    mix = mixture(layers[-1])
    parts, d, z0, z1 = log_parts(mix, u[i])
    r = softmax(parts, axis=1)                            # which component is responsible for this theta
    a, c = mix[2][..., 0], mix[2][..., 1]
    delta = np.stack([mix[0] - r, -r * z0 * a, -r * (z0 * mix[3] + z1 * c), r * (z0 * a * d[..., 0] - 1),
                      r * (z1 * c * d[..., 1] - 1), r * z0 * d[..., 1]], -1).reshape(BATCH, -1) / BATCH
    gw, gb = [], []
    for k in (2, 1, 0):
        gw.insert(0, layers[k].T @ delta)
        gb.insert(0, delta.sum(0))
        if k:
            delta = (delta @ weights[k].T) * (1 - layers[k]**2)
    rate = 0.004 * (1 - 0.97 * step / STEPS)
    for p, g, mi, vi in zip(params, gw + gb, m, v):       # Adam
        g = np.clip(g, -5, 5)
        mi += 0.1 * (g - mi)
        vi += 0.001 * (g**2 - vi)
        p -= rate * mi / (1 - 0.9**step) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)

# --- one observed outbreak: the network's answer and the exact one -------
observed = simulate(np.array([[TRUE_R0, TRUE_DAYS]]))
cloud = unstretch(sample(mixture(forward(observed)[-1]), 2000)[0])
n, hidden = 60, 10 ** ((np.arange(8) + 0.5) / 8)
g0, g1 = (LOW + (HIGH - LOW) * ((np.arange(n) + 0.5) / n)[:, None]).T
R0, DAYS, FIRST = (a.ravel() for a in np.meshgrid(g0, g1, hidden, indexing="ij"))
mean = expected_reports(R0, DAYS, FIRST)
loglik = (observed * np.log(mean + 1e-9) - mean - gammaln(observed + 1)).sum(1).reshape(n, n, 8)
exact = softmax(logsumexp(loglik, axis=2))                # add up over the hidden number of first cases
ordered = np.sort(exact.ravel())[::-1]
level = ordered[np.searchsorted(np.cumsum(ordered), 0.9)]
cell = np.minimum(((cloud - LOW) / (HIGH - LOW) * n).astype(int), n - 1)

# --- honesty test on 500 new outbreaks -----------------------------------
theta_new = rng.uniform(LOW, HIGH, (500, 2))
mix = mixture(forward(simulate(theta_new))[-1])
at_truth = logsumexp(log_parts(mix, stretch(theta_new))[0], axis=1)
draws = sample(mix, 100)
at_draws = np.stack([logsumexp(log_parts(mix, draws[:, j])[0], axis=1) for j in range(100)], 1)
rank = (at_draws > at_truth[:, None]).mean(1)             # share of samples more probable than the truth
promised = np.linspace(0, 1, 21)
real = [(rank <= a).mean() for a in promised]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["data", "data"], ["posterior", "honest"]], figsize=(9, 7), width_ratios=[3, 2],
                             height_ratios=[1, 1.4], layout="constrained")
weeks = np.arange(1, WEEKS + 1)
low, middle, high = np.quantile(simulate(cloud[:500]), [0.05, 0.5, 0.95], axis=0)
ax["data"].fill_between(weeks, low, high, alpha=0.25, label="new simulations from the posterior, 90% band")
ax["data"].plot(weeks, middle)
ax["data"].plot(weeks, observed[0], "o", color="C1", label="observed outbreak")
ax["data"].set(xlabel="week", ylabel="reported cases")
ax["data"].legend()
ax["posterior"].plot(*cloud.T, ".", ms=3, alpha=0.3, label="network's posterior")
ax["posterior"].contour(g0, g1, exact.T, levels=[level], colors="k")
ax["posterior"].plot([], [], "k", label="exact: 90% region")
ax["posterior"].plot(TRUE_R0, TRUE_DAYS, "x", color="C1", ms=10, mew=3, label="truth")
ax["posterior"].set(xlabel="R₀", ylabel="infectious time (days)", xlim=(LOW[0], HIGH[0]), ylim=(LOW[1], HIGH[1]))
ax["posterior"].legend(loc="lower right")
ax["honest"].plot([0, 1], [0, 1], "--", color="0.6", label="honest")
ax["honest"].plot(promised, real, label="network, 500 new outbreaks")
ax["honest"].set(title="below the line = overconfident", xlabel="promised", ylabel="truth really inside")
ax["honest"].legend()

for j, name in enumerate(["R0", "days"]):
    cdf = np.cumsum(exact.sum(1 - j))
    e = np.interp([0.05, 0.95], cdf, LOW[j] + (HIGH[j] - LOW[j]) * np.arange(1, n + 1) / n)
    q = np.quantile(cloud[:, j], [0.05, 0.95])
    print(f"{name:<5} 90% range    network {q[0]:.1f} to {q[1]:.1f}    exact {e[0]:.1f} to {e[1]:.1f}")
print(f"samples inside the exact 90% region     {np.mean(exact[cell[:, 0], cell[:, 1]] >= level):.0%}")
print(f"a 90% region really holds the truth in  {np.mean(rank <= 0.9):.0%} of new outbreaks")
plt.show()
