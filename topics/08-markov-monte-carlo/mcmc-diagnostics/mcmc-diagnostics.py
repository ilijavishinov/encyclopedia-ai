"""MCMC diagnostics: can you trust these chains?

Runs four Metropolis chains on a one- or two-bump target and computes R-hat,
the effective sample size and the rank plot from scratch.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, rankdata

# --- knobs (same as on the page) ---------------------------------------
DISTANCE = 8.0        # distance between the two bumps (0 = one bump; the page starts with 0)
PROPOSAL_SIZE = 1.0   # page default: 2.5
START = "wide"        # wide (-10, -4, 4, 10), left (all in the left bump), same (all at 0)
DRAWS = 1000          # per chain
WARM_UP = 0.2         # fraction thrown away
SEED = 4


def log_target(x):
    return np.logaddexp(norm.logpdf(x, -DISTANCE / 2), norm.logpdf(x, DISTANCE / 2))


def metropolis(x, rng):
    """Four random-walk chains side by side: draws x chains."""
    out, accepted = np.empty((DRAWS, len(x))), 0
    for i in range(DRAWS):
        proposal = x + PROPOSAL_SIZE * rng.normal(size=len(x))
        ok = np.log(rng.random(len(x))) < log_target(proposal) - log_target(x)
        x = np.where(ok, proposal, x)
        accepted += ok.mean() / DRAWS
        out[i] = x
    return out, accepted


def split(chains):
    """Cut every chain in half, so that a slow drift inside one chain is noticed too."""
    half = len(chains) // 2
    return np.hstack([chains[:half], chains[-half:]])


def basic_rhat(chains):
    """Gelman & Rubin (1992): total spread relative to the spread within chains."""
    n = len(chains)
    within = chains.var(axis=0, ddof=1).mean()
    between = n * chains.mean(axis=0).var(ddof=1)
    return np.sqrt(((n - 1) / n * within + between / n) / within)


def rank_normalise(chains):
    ranks = rankdata(chains).reshape(chains.shape)
    return norm.ppf((ranks - 0.375) / (chains.size + 0.25))


def rhat(chains):
    """Vehtari et al. (2021): split and rank-normalised, for the location and for the spread."""
    s = split(chains)
    return max(basic_rhat(rank_normalise(s)), basic_rhat(rank_normalise(np.abs(s - np.median(s)))))


def ess(chains):
    """Effective sample size from the autocorrelations, cut off by Geyer's rule."""
    n, m = chains.shape
    d = chains - chains.mean(axis=0)
    autocovariance = np.array([np.sum(d[t:] * d[:n - t]) / (n * m) for t in range(n)])
    within = chains.var(axis=0, ddof=1).mean()
    total = (n - 1) / n * within + chains.mean(axis=0).var(ddof=1)
    rho = 1 - (within - autocovariance * n / (n - 1)) / total
    rho[0] = 1
    pairs = rho[:n // 2 * 2].reshape(-1, 2).sum(axis=1)               # sums of two neighbouring lags
    negative = np.flatnonzero(pairs < 0)
    pairs = np.minimum.accumulate(pairs[:negative[0]] if len(negative) else pairs)
    time = max(2 * pairs.sum() - 1, 1 / np.log10(n * m))
    return n * m / time


# --- run and diagnose -----------------------------------------------------
starts = {"wide": [-10, -4, 4, 10], "same": [0] * 4,
          "left": -DISTANCE / 2 + np.array([-0.75, -0.25, 0.25, 0.75])}
trace, accepted = metropolis(np.array(starts[START], dtype=float), np.random.default_rng(SEED))
chains = trace[round(WARM_UP * DRAWS):]
error = chains.std(ddof=1) / np.sqrt(ess(split(chains)))

# --- draw ---------------------------------------------------------------
colors = ["C0", "C1", "C2", "C6"]
fig, ax = plt.subplot_mosaic([["trace", "trace", "trace", "target"], ["acf", "acf", "rank", "rank"]],
                             figsize=(9.5, 6.5), layout="constrained")
for j, color in enumerate(colors):
    ax["trace"].plot(trace[:, j], color=color, lw=0.8, alpha=0.8, label=f"chain {j + 1}")
ax["trace"].axvspan(0, WARM_UP * DRAWS, color="0.6", alpha=0.25)
ax["trace"].set(title="traces (grey: warm-up)", xlabel="iteration", ylabel="x", xlim=(0, DRAWS))
ax["trace"].legend(loc="upper right", ncols=4)
y = np.linspace(*ax["trace"].get_ylim(), 400)
ax["target"].fill_betweenx(y, np.exp(log_target(y)) / 2, color="0.6", alpha=0.3, label="target")
ax["target"].hist(chains.ravel(), bins=50, density=True, orientation="horizontal", histtype="step",
                  color="k", label="all draws")
ax["target"].set(title="target and draws", ylim=ax["trace"].get_ylim(), xlabel="density")
ax["target"].legend()

d = chains - chains.mean(axis=0)
acf = [np.mean(np.sum(d[t:] * d[:len(d) - t], axis=0) / np.sum(d * d, axis=0)) for t in range(1, 41)]
ax["acf"].bar(range(1, 41), acf, color="C5", alpha=0.8)
ax["acf"].set(title="autocorrelation within chains", xlabel="lag", ylim=(-0.25, 1))
ranks = rankdata(chains).reshape(chains.shape) / chains.size
for j, color in enumerate(colors):
    counts = np.histogram(ranks[:, j], bins=20, range=(0, 1))[0]
    ax["rank"].stairs(counts / len(chains) * 20, np.linspace(0, 1, 21), color=color, lw=1.6)
ax["rank"].axhline(1, color="k", ls="--", lw=1)
ax["rank"].set(title="rank plot: should be flat at 1", xlabel="rank among all draws",
               ylabel="relative count", ylim=(0, None))

print(f"R-hat (want < 1.01)      {rhat(chains):.3f}   original 1992 version {basic_rhat(chains):.3f}")
print(f"effective sample size    {ess(rank_normalise(split(chains))):.0f} of {chains.size}")
print(f"estimated mean (true 0)  {chains.mean():.2f} ± {error:.3f}")
print(f"estimated sd / true sd   {chains.std():.2f} / {np.sqrt(1 + DISTANCE**2 / 4):.2f}")
print(f"proposals accepted       {accepted:.0%}")
plt.show()
