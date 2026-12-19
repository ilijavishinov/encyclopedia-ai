"""Method of moments.

Fits a distribution by matching its mean and variance to the sample's, shows the
"moment map" behind it, and compares the result with maximum likelihood.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.special import digamma, polygamma

# --- knobs (same as on the page) ---------------------------------------
FAMILY = "gamma"  # gamma (shape, scale), beta (a, b), uniform (on [-P1, P2])
P1 = 2.0          # true first parameter
P2 = 2.0          # true second parameter
N = 60            # sample size
REPEATS = 400     # datasets used to compare the two methods
SEED = 5


# --- the method: solve "theory = sample" for the parameters --------------
def from_moments(mean, var):
    if FAMILY == "gamma":             # mean = k*scale, var = k*scale^2
        return mean**2 / var, var / mean
    if FAMILY == "beta":              # a + b follows from how small the variance is
        total = mean * (1 - mean) / var - 1
        return mean * total, (1 - mean) * total
    half = np.sqrt(3 * var)           # uniform: var = width^2 / 12
    return mean - half, mean + half


def maximum_likelihood(x):
    """The competitor. Newton's method where there is no closed form."""
    if FAMILY == "uniform":
        return x.min(), x.max()
    if FAMILY == "gamma":
        s = np.log(x.mean()) - np.log(x).mean()
        k = (3 - s + np.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)
        for _ in range(6):
            k -= (np.log(k) - digamma(k) - s) / (1 / k - polygamma(1, k))
        return k, x.mean() / k
    p = np.array(from_moments(x.mean(), x.var()))
    target = np.array([np.log(x).mean(), np.log1p(-x).mean()])
    for _ in range(15):
        both = polygamma(1, p.sum())
        hessian = np.diag(polygamma(1, p)) - both
        p = np.maximum(p / 3, p + np.linalg.solve(hessian, target - digamma(p) + digamma(p.sum())))
    return tuple(p)


def distribution(p):
    if FAMILY == "gamma":
        return stats.gamma(p[0], scale=p[1])
    return stats.beta(*p) if FAMILY == "beta" else stats.uniform(p[0], p[1] - p[0])


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
truth = (-P1, P2) if FAMILY == "uniform" else (P1, P2)
true_dist = distribution(truth)
samples = true_dist.rvs((REPEATS, N), random_state=rng)
moments = np.c_[samples.mean(1), samples.var(1)]
mom = np.array([from_moments(m, v) for m, v in moments])
mle = np.array([maximum_likelihood(x) for x in samples])
x = samples[0]                        # the dataset shown in detail


def rmse(estimates):
    return np.sqrt(np.mean((estimates[:, 0] - truth[0]) ** 2))


# --- draw ---------------------------------------------------------------
fig, (top, mid, bottom) = plt.subplots(3, 1, figsize=(8, 9.5), height_ratios=[1.5, 1, 1],
                                       layout="constrained")
first, second = {"gamma": ("shape k", "scale"), "beta": ("a", "b"),
                 "uniform": ("lower end", "upper end")}[FAMILY]

# every point of the (mean, variance) plane is one member of the family: draw its parameters as contours
mean, var = true_dist.mean(), true_dist.var()
m = np.linspace(*np.quantile(moments[:, 0], [0, 1]) + np.array([-1, 1]) * np.ptp(moments[:, 0]) / 2, 300)
v = np.linspace(var / 50, moments[:, 1].max() * 1.15, 300)
m = m[(m > 0) & (m < 1)] if FAMILY == "beta" else m[m > 0] if FAMILY == "gamma" else m
A, B = from_moments(*np.meshgrid(m, v))
levels = np.arange(-12, 13) if FAMILY == "uniform" else 2.0 ** np.arange(-2, 6)
for values, color in [(A, "C2"), (B, "C6")]:
    top.clabel(top.contour(m, v, values, levels=levels, colors=color, linewidths=1), fontsize=8)
top.plot(*moments.T, ".", color="0.6", ms=4, label=f"{REPEATS} samples")
top.plot(mean, var, "kx", ms=9, mew=2, label="truth")
top.plot(*moments[0], "o", color="C1", ms=9, label="this sample")
top.set(title=f"moment map: green = constant {first}, purple = constant {second}", xlabel="mean",
        ylabel="variance")
top.legend(loc="upper left")

t = np.linspace(min(x.min(), true_dist.ppf(0.0005)), max(x.max(), true_dist.ppf(0.995)), 500)
mid.hist(x, 25, density=True, color="0.85", label="this sample")
mid.plot(t, true_dist.pdf(t), "k--", lw=1.2, label="true density")
mid.plot(t, distribution(mle[0]).pdf(t), color="C0", label="maximum likelihood fit")
mid.plot(t, distribution(mom[0]).pdf(t), color="C1", label="moment fit")
mid.set(xlabel="x", ylabel="density")
mid.legend()

bins = np.linspace(*np.quantile(np.r_[mom[:, 0], mle[:, 0]], [0.002, 0.99]), 28)
bottom.hist(mom[:, 0], bins, color="C1", alpha=0.5, label="method of moments")
bottom.hist(mle[:, 0], bins, color="C0", alpha=0.5, label="maximum likelihood")
bottom.axvline(truth[0], color="k", ls="--", label="true value")
bottom.set(xlabel=f"estimated {first}", ylabel="datasets")
bottom.legend()

print(f"this sample: mean {moments[0, 0]:.3f}, variance {moments[0, 1]:.3f}")
print(f"moment fit:  {first} = {mom[0, 0]:.2f}, {second} = {mom[0, 1]:.2f}")
print(f"truth:       {first} = {truth[0]:g}, {second} = {truth[1]:g}")
print(f"typical error of {first}: moments {rmse(mom):.3f}, maximum likelihood {rmse(mle):.3f}")
if FAMILY == "gamma":
    efficiency = 1 / (2 * (P1 + 1) * (P1 * polygamma(1, P1) - 1))
    print(f"large-sample efficiency of the moment estimate: {efficiency:.0%}")
if FAMILY == "uniform":
    impossible = (mom[:, 0] > samples.min(1)) | (mom[:, 1] < samples.max(1))
    print(f"moment fits that exclude some of their own data: {impossible.mean():.0%}")
plt.show()
