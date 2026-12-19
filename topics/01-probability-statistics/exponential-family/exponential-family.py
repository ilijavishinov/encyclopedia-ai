"""Exponential family: everything follows from the log-partition function A.

Takes one family, reads its mean and variance off the slope and curvature of A,
and fits the natural parameter to a sample by matching the slope to the sample mean.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import simpson
from scipy.special import expit, gammaln, xlogy

# --- knobs (same as on the page) ---------------------------------------
FAMILY = "poisson"  # bernoulli, poisson, geometric, exponential, normal, gamma
ETA = None          # natural parameter; None = the start value of the family
N = 20              # sample size
SEED = 1

rng = np.random.default_rng(SEED)
counts, line = np.arange, lambda a, b: np.linspace(a, b, 6001)   # discrete or continuous support
FAMILIES = {        # all with T(x) = x, so log p(x | eta) = log_h(x) + eta * x - A(eta)
    "bernoulli": dict(
        A=lambda e: np.logaddexp(0, e), log_h=lambda x: 0 * x, support=counts(2), start=2.0,
        shown=(-4, 4), valid=(-40, 40), usual=lambda e: f"p = {expit(e):.3f}",
        sample=lambda e: rng.binomial(1, expit(e), N)),
    "poisson": dict(
        A=np.exp, log_h=lambda x: -gammaln(x + 1), support=counts(81), start=1.0, shown=(-1.5, 2.5),
        valid=(-40, 6), usual=lambda e: f"λ = {np.exp(e):.3f}", sample=lambda e: rng.poisson(np.exp(e), N)),
    "geometric": dict(  # number of failures before the first success
        A=lambda e: -np.log(-np.expm1(e)), log_h=lambda x: 0 * x, support=counts(501), start=-0.7,
        shown=(-3, -0.15), valid=(-40, -1e-4), usual=lambda e: f"success probability = {-np.expm1(e):.3f}",
        sample=lambda e: rng.geometric(-np.expm1(e), N) - 1),
    "exponential": dict(
        A=lambda e: -np.log(-e), log_h=lambda x: 0 * x, support=line(0, 200), start=-1.0,
        shown=(-4, -0.25), valid=(-1e4, -1e-3), usual=lambda e: f"rate λ = {-e:.3f}",
        sample=lambda e: rng.exponential(-1 / e, N)),
    "normal": dict(     # known sigma = 1
        A=lambda e: e**2 / 2, log_h=lambda x: -x**2 / 2 - 0.5 * np.log(2 * np.pi), support=line(-15, 15),
        start=0.5, shown=(-3, 3), valid=(-1e4, 1e4), usual=lambda e: f"μ = {e:.3f}",
        sample=lambda e: rng.normal(e, 1, N)),
    "gamma": dict(      # known shape = 3
        A=lambda e: -3 * np.log(-e), log_h=lambda x: xlogy(2, x) - gammaln(3), support=line(0, 150),
        start=-1.0, shown=(-4, -0.3), valid=(-1e4, -1e-3), usual=lambda e: f"rate β = {-e:.3f}",
        sample=lambda e: rng.gamma(3, -1 / e, N)),
}
family = FAMILIES[FAMILY]
A, support, usual = family["A"], family["support"], family["usual"]
discrete = support.dtype.kind == "i"


def density(x, eta):
    return np.exp(family["log_h"](x) + eta * x - A(eta))


def slope(eta, h=1e-5):
    return (A(eta + h) - A(eta - h)) / (2 * h)


def curvature(eta, h=1e-3):
    return (A(eta + h) - 2 * A(eta) + A(eta - h)) / h**2


def moments(eta):
    """Mean and variance summed directly from the distribution, without using A's derivatives."""
    total = np.sum if discrete else lambda values: simpson(values, x=support)
    p = density(support, eta)
    mean = total(support * p)
    return mean, total(support**2 * p) - mean**2


def maximum_likelihood(sample_mean):
    """Solve A'(eta) = sample mean. A is convex, so its slope only rises and bisection works."""
    low, high = family["valid"]
    if slope(low) >= sample_mean - 1e-9 or slope(high) <= sample_mean + 1e-9:
        return None                # no tangent of A is that steep (or that flat)
    for _ in range(200):
        middle = (low + high) / 2
        low, high = (middle, high) if slope(middle) < sample_mean else (low, middle)
    return middle


# --- compute ------------------------------------------------------------
eta = family["start"] if ETA is None else ETA
mean, variance = moments(eta)
sample = family["sample"](eta)
eta_hat = maximum_likelihood(sample.mean())

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
etas = np.linspace(*family["shown"], 300)
left.plot(etas, A(etas), lw=2.5, label="log-partition A(η)")
left.set(title=f"{FAMILY}: the slope of A is the mean", xlabel="natural parameter η", ylabel="A(η)")
left.margins(y=0.12)
left.set(xlim=family["shown"], ylim=left.get_ylim())    # freeze: the tangents may leave the plot
left.axline((eta, A(eta)), slope=slope(eta), color="C1", ls="--", label="tangent at η: slope E[T]")
left.plot(eta, A(eta), "o", color="C1")
if eta_hat is not None:
    left.axline((eta_hat, A(eta_hat)), slope=sample.mean(), color="C2", ls="--",
                label="tangent with slope = sample mean")
    left.plot(eta_hat, A(eta_hat), "o", color="C2", clip_on=True)
left.legend()

reach = 4.5 * np.sqrt(variance)
if discrete:
    x = support[:max(2, int(np.ceil(mean + reach)) + 1)]
    share = np.array([(sample == value).mean() for value in x])
    right.bar(x, density(x, eta), alpha=0.45, label=f"p(x | η), {usual(eta)}")
    right.set_xticks(x[::1 + len(x) // 12])
    right.plot(x[share > 0], share[share > 0], "o", color="C2", label=f"sample of n = {N}")
else:
    x = np.linspace(max(support[0], mean - reach), mean + reach, 300)
    right.hist(sample, np.linspace(x[0], x[-1], 31), weights=np.full(N, 30 / (N * np.ptp(x))),
               color="C2", alpha=0.35, label=f"sample of n = {N}")
    right.plot(x, density(x, eta), lw=2.2, label=f"p(x | η), {usual(eta)}")
right.axvline(mean, color="C1", ls="--", label="mean E[T] = A′(η)")
right.set(title="the distribution and a sample from it", xlabel="x  (T(x) = x)",
          ylabel="probability" if discrete else "density")
right.legend()

print(f"family                  {FAMILY}, η = {eta:g}  ->  {usual(eta)}")
print(f"slope A'(η)             {slope(eta):.4f}   mean summed from p(x)      {mean:.4f}")
print(f"curvature A''(η)        {curvature(eta):.4f}   variance summed from p(x)  {variance:.4f}")
print(f"sample mean             {sample.mean():.3f}")
print("estimate of η           " + ("none: the sample mean is at the edge of what any η can produce"
                                    if eta_hat is None else f"{eta_hat:.3f}  ->  {usual(eta_hat)}"))
plt.show()
