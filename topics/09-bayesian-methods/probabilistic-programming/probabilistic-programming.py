"""Probabilistic programming.

A complete miniature probabilistic programming language. A model is an ordinary
Python function that calls t.sample (an unknown) and t.observe (data). Two
general engines work for every model: single-site Metropolis-Hastings and
importance sampling from the prior.
"""
from collections import namedtuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import betaln, gammaln, logsumexp

# --- knobs (same as on the page) ---------------------------------------
MODEL = "regression"   # regression, centred, outliers, robust, change point, trick coin
ENGINE = "metropolis"  # metropolis or importance
STEPS = 5000           # program runs per chain (4 chains), the first 1000 are warm-up
SEED = 4

# --- distributions: how to draw, log density, kind of value ------------
Dist = namedtuple("Dist", "draw logp kind")


def Normal(m, s):
    return Dist(lambda: rng.normal(m, s), lambda x: -0.5 * ((x - m) / s) ** 2 - np.log(s) - 0.9189, "real")


def HalfNormal(s):
    return Dist(lambda: abs(rng.normal(0, s)), lambda x: -0.5 * (x / s) ** 2 - np.log(s) - 0.2258, "positive")


def StudentT(df, m, s):
    c = gammaln((df + 1) / 2) - gammaln(df / 2) - 0.5 * np.log(df * np.pi)
    return Dist(lambda: m + s * rng.standard_t(df),
                lambda x: c - np.log(s) - (df + 1) / 2 * np.log1p(((x - m) / s) ** 2 / df), "real")


def Exponential(rate):
    return Dist(lambda: rng.exponential(1 / rate), lambda x: np.log(rate) - rate * x, "positive")


def Beta(a, b):
    return Dist(lambda: rng.beta(a, b),
                lambda x: (a - 1) * np.log(x) + (b - 1) * np.log(1 - x) - betaln(a, b), "unit")


def Bernoulli(p):
    return Dist(lambda: int(rng.random() < p), lambda x: np.log(np.where(x, p, 1 - p)), "binary")


def Poisson(rate):
    return Dist(lambda: rng.poisson(rate), lambda x: x * np.log(rate) - rate - gammaln(x + 1), "integer")


def DiscreteUniform(lo, hi):
    return Dist(lambda: rng.integers(lo, hi + 1),
                lambda x: -np.log(hi - lo + 1) if lo <= x <= hi else -np.inf, "integer")


class Trace:
    """One run of a program: every random choice by name, plus the log probabilities."""

    def __init__(self, model, known=()):
        self.known = dict(known)                           # values to reuse; missing ones are drawn afresh
        self.values, self.kinds, self.logp, self.loglik, self.fresh = {}, {}, {}, 0.0, 0.0
        self.result = model(self)

    def sample(self, name, dist):
        x = self.values[name] = self.known[name] if name in self.known else dist.draw()
        self.kinds[name], self.logp[name] = dist.kind, float(dist.logp(x))
        self.fresh += 0.0 if name in self.known else self.logp[name]
        return x

    def observe(self, dist, data):
        self.loglik += float(np.sum(dist.logp(data)))


# --- inference engines: they know nothing about the model --------------
def propose(x, kind, scale):
    """New value and log q(back) - log q(forward)."""
    z = scale * rng.normal()
    if kind == "real":
        return x + z, 0.0
    if kind == "positive":                                 # a step on the log scale
        return x * np.exp(z), z
    if kind == "unit":                                     # a step on the log-odds scale
        new = 1 / (1 + (1 - x) / x * np.exp(-z))
        return new, np.log(new * (1 - new) / (x * (1 - x)))
    return (1 - x if kind == "binary" else x + rng.choice([-1, 1]) * rng.integers(1, 4)), 0.0


def metropolis(model, warmup=1000):
    trace, scale, kept = Trace(model), {}, []
    for it in range(STEPS):
        name = rng.choice(list(trace.values))              # change one choice and re-run the program
        value, log_q = propose(trace.values[name], trace.kinds[name], scale.setdefault(name, 1.0))
        new = Trace(model, {**trace.values, name: value})
        gone = sum(lp for k, lp in trace.logp.items() if k not in new.values)
        log_a = (sum(new.logp.values()) + new.loglik - sum(trace.logp.values()) - trace.loglik
                 + log_q + gone - new.fresh + np.log(len(trace.values) / len(new.values)))
        accept = np.exp(min(0.0, log_a))
        trace = new if rng.random() < accept else trace
        if it < warmup:
            scale[name] *= np.exp(0.1 * (accept - 0.4))    # tune the step size
        else:
            kept.append(trace)
    return kept


def importance(model, runs=20000):
    guesses = [Trace(model) for _ in range(runs)]          # run from the prior, weigh by fit
    log_w = np.array([t.loglik for t in guesses])
    w = np.exp(log_w - logsumexp(log_w))
    print(f"importance sampling: {runs} runs are worth {1 / (w ** 2).sum():.0f} effective samples")
    return [guesses[i] for i in rng.choice(runs, 4000, p=w / w.sum())]


def diagnose(chains):
    """R-hat and effective sample size from the spread within and between chains."""
    n = chains.shape[1]
    within = chains.var(1, ddof=1).mean()
    total = (n - 1) / n * within + chains.mean(1).var(ddof=1)
    f = np.fft.rfft(chains - chains.mean(1, keepdims=True), 2 * n)
    rho = 1 - (within - np.fft.irfft(f * f.conj())[:, :n].mean(0) / n) / total
    pairs = rho[1:n - 1:2] + rho[2:n:2]
    cut = np.argmax(pairs < 0) if (pairs < 0).any() else len(pairs)
    return np.sqrt(total / within), min(chains.size, chains.size / (1 + 2 * pairs[:cut].sum()))


# --- the models: ordinary functions ------------------------------------
def regression(t, centre=0.0, noise=Normal):
    a = t.sample("a", Normal(0, 10))
    b = t.sample("b", Normal(0, 5))
    sigma = t.sample("sigma", HalfNormal(5))
    t.observe(noise(a + b * (x - centre), sigma), y)
    return a + b * (x - centre)


def change_point(t):
    day = t.sample("day", DiscreteUniform(1, 39))
    before, after = t.sample("before", Exponential(0.2)), t.sample("after", Exponential(0.2))
    rate = np.where(x < day, before, after)
    t.observe(Poisson(rate), y)
    return rate


def trick_coin(t):
    trick = t.sample("trick", Bernoulli(0.1))
    p = t.sample("p", Beta(2, 2)) if trick else 0.5        # this choice exists only for a trick coin
    t.observe(Bernoulli(p), y)
    return np.full(len(y), p)


# --- compute -----------------------------------------------------------
rng = np.random.default_rng(SEED)
x = np.arange(20) / 2
y = 1 + 0.8 * x + 0.7 * rng.normal(size=20)
model = regression
if MODEL == "centred":
    def model(t): return regression(t, centre=4.75)
elif MODEL in ("outliers", "robust"):
    y[[14, 17, 19]] -= [8, 9, 10]
    def model(t): return regression(t, noise=Normal if MODEL == "outliers" else lambda m, s: StudentT(3, m, s))
elif MODEL == "change point":
    x, model = np.arange(40), change_point
    y = rng.poisson(np.where(x < 22, 3, 7))
elif MODEL == "trick coin":
    x, y, model = np.arange(12), np.array([1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1]), trick_coin
chains = [metropolis(model) for _ in range(4)] if ENGINE == "metropolis" else [importance(model)]
draws = [t for c in chains for t in c]
names = list(dict.fromkeys(k for t in draws for k in t.values))
for k in names:
    v = np.array([t.values[k] for t in draws if k in t.values], float)
    line = f"{k:7s} mean {v.mean():6.2f}   sd {v.std():5.2f}   90% {np.quantile(v, 0.05):6.2f} to {np.quantile(v, 0.95):5.2f}"
    if len(chains) > 1 and len(v) == len(draws):
        line += "   R-hat {:.3f}   effective samples {:.0f}".format(*diagnose(v.reshape(4, -1)))
    print(line)

# --- draw --------------------------------------------------------------
fig = plt.figure(figsize=(9, 7), layout="constrained")
grid = fig.add_gridspec(3, len(names))
ax = fig.add_subplot(grid[0, :])
ax.plot(x, np.array([t.result for t in draws[:: len(draws) // 60]]).T, color="C0", lw=0.8, alpha=0.3)
ax.plot(x, y, "ko", ms=4)
ax.set(title=f"{MODEL}: data and what the program returns for 60 posterior draws", xlabel="x")
for i, k in enumerate(names):
    v = [np.array([t.values.get(k, np.nan) for t in c], float) for c in chains]
    ax, trace = fig.add_subplot(grid[1, i]), fig.add_subplot(grid[2, i])
    flat = np.concatenate(v)
    flat = flat[~np.isnan(flat)]
    whole = np.all(flat == flat.round())
    ax.hist(flat, np.arange(flat.min(), flat.max() + 2) - 0.5 if whole else 40, density=True, alpha=0.7)
    ax.set(title=f"posterior of {k}", yticks=[])
    for c in v:
        trace.plot(c, lw=0.5)
    trace.set(title=f"trace of {k}", xlabel="recorded draw")
plt.show()
