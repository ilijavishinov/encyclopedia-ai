"""Laplace approximation.

Climbs to the peak of a posterior with Newton's method, puts a Gaussian with
the same curvature there, and compares it with the exact answer.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit, gammaln, logit

# --- knobs (same as on the page) ---------------------------------------
TARGET = "success rate"     # success rate, event rate, logistic slope, sign ambiguity
COORDINATES = "natural"     # natural, unbounded
N = 10                      # observations
START = None                # starting point of the climb; None = a sensible default
SEED = 1
SIZES = [5, 10, 20, 40, 80, 160, 320, 640]

rng = np.random.default_rng(SEED)
x_all = rng.normal(0, 1.5, 640)                              # logistic data, true slope 1.6
sign = np.where(rng.random(640) < expit(1.6 * x_all), 1, -1) * x_all
y_all = 1 + 0.5 * rng.normal(size=640)                       # sign data: y = w^2 + noise, w = 1


def log_joint(t, n):
    """log p(data, t), everything normalised, so its integral is the evidence p(data)."""
    t = np.asarray(t, float)
    if TARGET == "success rate":                             # flat prior, 20% successes
        k = round(0.2 * n)
        return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + k * np.log(t) + (n - k) * np.log1p(-t)
    if TARGET == "event rate":                               # prior Exp(1), 0.4 events per day
        s = round(0.4 * n)
        return s * np.log(n * t) - n * t - gammaln(s + 1) - t
    if TARGET == "logistic slope":                           # prior Normal(0, 4^2)
        prior = -0.5 * (t / 4) ** 2 - np.log(4 * np.sqrt(2 * np.pi))
        return prior - np.logaddexp(0, -np.multiply.outer(t, sign[:n])).sum(-1)
    prior = -0.5 * t**2 - 0.5 * np.log(2 * np.pi)            # prior Normal(0, 1), noise sd 0.5
    error = y_all[:n] - np.multiply.outer(t**2, np.ones(n))
    return prior - 2 * (error**2).sum(-1) - n * np.log(0.5 * np.sqrt(2 * np.pi))


identity = (lambda u: u, lambda t: t, lambda u: np.zeros_like(u))
TARGETS = {    # support, default start, unbounded coordinates (u -> t, t -> u, log |dt/du|)
    "success rate": ((1e-6, 1 - 1e-6), 0.6, (expit, logit, lambda u: np.log(expit(u) * expit(-u)))),
    "event rate": ((1e-6, 9), 1.6, (np.exp, np.log, lambda u: u)),
    "logistic slope": ((-4, 12), 0.2, identity),
    "sign ambiguity": ((-3, 3), 1.6, identity),
}
support, default_start, unbounded = TARGETS[TARGET]


def laplace(n, coordinates, start):
    """Newton's method on the log posterior; returns the path, the curvature and log p(data)."""
    to_t, to_u, log_stretch = unbounded if coordinates == "unbounded" else identity
    f = lambda u: log_joint(to_t(u), n) + log_stretch(u)     # a density picks up |dt/du|
    u, path, e = float(to_u(start)), [start], 1e-4
    for _ in range(60):
        slope = (f(u + e) - f(u - e)) / (2 * e)
        curvature = (f(u + e) - 2 * f(u) + f(u - e)) / e**2
        step = -slope / curvature if curvature < 0 else 0.15 * np.sign(slope)
        while not (support[0] < to_t(u + step) < support[1]) or f(u + step) < f(u) - 1e-9:
            step /= 2                                        # overshoot: move less
        if abs(step) < 1e-7:
            break
        u += step
        path.append(float(to_t(u)))
    log_evidence = f(u) + 0.5 * np.log(2 * np.pi / -curvature)
    gaussian = lambda t: np.exp(0.5 * curvature * (to_u(t) - u) ** 2 - log_stretch(to_u(t))) * np.sqrt(-curvature / 2 / np.pi)
    parabola = lambda t: 0.5 * curvature * (to_u(t) - u) ** 2 - log_stretch(to_u(t)) + log_stretch(u)
    return path, (-curvature) ** -0.5, log_evidence, gaussian, parabola


def exact(n):
    t = np.linspace(*support, 4001)
    logp = log_joint(t, n)
    p = np.exp(logp - logp.max())
    area = p.sum() * (t[1] - t[0])
    return t, p / area, logp.max() + np.log(area)


# --- compute ------------------------------------------------------------
start = default_start if START is None else START
path, sd, log_evidence, gaussian, parabola = laplace(N, COORDINATES, start)
t, p, log_exact = exact(N)
dt = t[1] - t[0]
q = gaussian(t)
impossible = max(0, 1 - q.sum() * dt)                         # Gaussian mass outside the support
mismatch = 0.5 * (np.abs(p - q).sum() * dt + impossible)      # total variation distance
kinds = ["natural"] if unbounded is identity else ["natural", "unbounded"]
errors = {c: [abs(laplace(n, c, start)[2] - exact(n)[2]) for n in SIZES] for c in kinds}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["dens", "dens"], ["log", "err"]], figsize=(9, 7), layout="constrained")
seen = np.interp([0.0003, 0.9997], np.cumsum(p) * dt, t)
view = (min(seen[0], *path), max(seen[1], *path))
ax["dens"].fill_between(t, p, alpha=0.2)
ax["dens"].plot(t, p, "C0", lw=2.5, label="exact posterior")
ax["dens"].plot(t, q, "C1", lw=2.5, label="Laplace approximation")
ax["dens"].set(title=f"{TARGET}, n = {N}, {COORDINATES} coordinates", xlabel=TARGET, ylabel="density", xlim=view, ylim=(0, None))
ax["dens"].legend()

logp = np.log(np.maximum(p, 1e-300)) - np.log(p.max())
ax["log"].plot(t, logp, "C0", lw=2.5, label="exact")
ax["log"].plot(t, parabola(t) + np.interp(path[-1], t, logp), "C1--", label="parabola at the peak")
ax["log"].plot(path, np.interp(path, t, logp), "o-", color="C3", lw=1, label="Newton steps")
ax["log"].set(title="the same in logs", xlabel=TARGET, ylabel="log density - max", xlim=view, ylim=(-9, 1.5))
ax["log"].legend()

for c, color in zip(kinds, ["C2", "C6"]):
    ax["err"].loglog(SIZES, errors[c], "o-", color=color, label=f"{c} coordinates")
ax["err"].axvline(N, color="0.5", ls=":")
ax["err"].set(title="error of the log evidence", xlabel="observations n", ylabel="nats", xticks=SIZES, xticklabels=SIZES)
ax["err"].minorticks_off()
ax["err"].legend()

print("Newton path          " + " -> ".join(f"{v:.3f}" for v in path))
print(f"exact mean, sd       {(t * p).sum() * dt:.3f}, {np.sqrt((t**2 * p).sum() * dt - ((t * p).sum() * dt) ** 2):.3f}")
print(f"Gaussian sd          {sd:.3f}" + (" (on the unbounded scale)" if COORDINATES == "unbounded" else ""))
print(f"log evidence         exact {log_exact:.3f}, Laplace {log_evidence:.3f}")
print(f"mismatch             {mismatch:.1%} (total variation), {impossible:.1%} on impossible values")
plt.show()
