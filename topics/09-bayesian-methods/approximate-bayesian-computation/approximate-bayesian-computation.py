"""Approximate Bayesian computation.

Infers a parameter without a likelihood: draw it from the prior, simulate data,
and keep the simulations whose summary is closest to the observed one. For the
mean of noisy values the exact posterior is known, which shows what ABC loses.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SIMULATOR = "epidemic"     # epidemic, or normal (mean of 20 values, exact answer known)
SUMMARY = "peak"           # epidemic: total, peak, day, first week; normal: mean, median, max, sd
KEEP = 1.0                 # keep the closest ... % of the simulations
ADJUST = False             # regression correction
SIMULATIONS = 20000
SEED = 3

TOWN, DAYS = 300, 60


def epidemic(r0):
    """One epidemic per entry of r0, all simulated at once; returns the number of infected per day."""
    ill = np.full(len(r0), 3)
    healthy, total, curve = TOWN - ill, ill.copy(), [ill]
    for day in range(1, DAYS + 1):
        new = rng.binomial(healthy, 1 - np.exp(-0.25 * r0 * ill / TOWN))    # chance to catch it today
        recovered = rng.binomial(ill, 1 - np.exp(-0.25))                    # about 4 days until recovery
        healthy, ill, total = healthy - new, ill + new - recovered, total + new
        curve.append(ill)
        if day == 7:
            first = total - 3
    curve = np.array(curve).T
    return curve, {"total": total, "peak": curve.max(1), "day": curve.argmax(1), "first week": first}


def normal(theta):
    values = theta[:, None] + rng.normal(size=(len(theta), 20))
    return values, {"mean": values.mean(1), "median": np.median(values, 1), "max": values.max(1),
                    "sd": values.std(1, ddof=1)}


def accept(summary, observed):
    """Indices of the KEEP % closest simulations, and the tolerance this implies."""
    distance = np.abs(summary - observed)
    order = np.argsort(distance, kind="stable")[:max(10, round(len(summary) * KEEP / 100))]
    return order, distance[order[-1]]


def regression_correction(theta, gap, tolerance):
    """Fit theta = a + b * gap near the observation and slide every point to gap = 0."""
    weight = np.sqrt(np.maximum(0, 1 - (gap / (tolerance or 1)) ** 2) + 1e-6)
    design = np.column_stack([np.ones_like(gap), gap])
    a, b = np.linalg.lstsq(design * weight[:, None], theta * weight, rcond=None)[0]
    return theta - b * gap, (a, b)


# --- compute -----------------------------------------------------------
rng = np.random.default_rng(SEED)
simulate, (low, high), truth = {"epidemic": (epidemic, (0.5, 6), 2.2), "normal": (normal, (-4, 4), 0.8)}[SIMULATOR]
real, stats = simulate(np.full(50, truth))
typical = np.flatnonzero(stats["total"] >= 60)[0] if SIMULATOR == "epidemic" else 0     # an outbreak that took off
observed = stats[SUMMARY][typical]
prior = rng.uniform(low, high, SIMULATIONS)
fake, stats_fake = simulate(prior)
kept, eps = accept(stats_fake[SUMMARY], observed)
posterior, line = prior[kept], None
if ADJUST:
    posterior, line = regression_correction(posterior, stats_fake[SUMMARY][kept] - observed, eps)
print(f"observed {SUMMARY}: {observed:.3g}, kept {len(kept)} of {SIMULATIONS}, tolerance ±{eps:.3g}")
print(f"ABC posterior {posterior.mean():.2f} ± {posterior.std():.2f}, true value {truth}")
for name, s in stats_fake.items():                     # how informative is each summary?
    ids, _ = accept(s, stats[name][typical])
    print(f"  with summary {name:10s}: {prior[ids].mean():5.2f} ± {prior[ids].std():.2f}")
if SIMULATOR == "normal":
    exact_mean, exact_sd = real[typical].mean(), 1 / np.sqrt(20)
    print(f"exact posterior {exact_mean:.2f} ± {exact_sd:.2f}")

# --- draw --------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(8, 9), layout="constrained")
if SIMULATOR == "epidemic":
    top.plot(fake[:40].T, color="0.6", lw=0.6)
    top.plot(fake[kept[:40]].T, color="C0", lw=0.6)
    top.plot(real[typical], "k", lw=3)
    top.set(title="observed epidemic (black), accepted (blue) and other simulations", xlabel="day", ylabel="infected")
else:
    top.hist([real[typical], fake[0]], 12, label=["observed", f"simulated with θ = {prior[0]:.2f}"], color=["k", "C1"])
    top.set(title="observed values and one simulation", xlabel="value")
    top.legend()
some = np.arange(0, SIMULATIONS, 8)
middle.plot(prior[some], stats_fake[SUMMARY][some], ".", color="0.6", ms=2, label="simulations")
middle.plot(prior[kept], stats_fake[SUMMARY][kept], ".", color="C0", ms=3, label="accepted")
middle.axhline(observed, color="k", lw=1.2, label="observed")
if line:
    gap = np.array([-eps, eps])
    middle.plot(line[0] + line[1] * gap, observed + gap, color="C1", lw=3, label="local regression")
middle.set(title="which parameters give the observed summary?", ylabel=SUMMARY, xlim=(low, high))
middle.legend(loc="upper left")
bottom.hist(posterior, 60, (low, high), density=True, alpha=0.6, label="ABC posterior")
bottom.axhline(1 / (high - low), color="0.4", ls=":", label="prior")
bottom.axvline(truth, color="k", ls="--", label="true value")
if SIMULATOR == "normal":
    grid = np.linspace(low, high, 400)
    bottom.plot(grid, np.exp(-0.5 * ((grid - exact_mean) / exact_sd) ** 2) / exact_sd / np.sqrt(2 * np.pi), "C1",
                lw=2.5, label="exact posterior")
bottom.set(xlabel="R0" if SIMULATOR == "epidemic" else "mean θ", xlim=(low, high))
bottom.legend()
plt.show()
