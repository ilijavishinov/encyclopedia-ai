"""Hypergeometric distribution: counting marked items in a sample without replacement.

Draws samples from an urn many times, compares the counts with the exact formula and with the
binomial (draws with replacement), then uses the last draw for a test and a population estimate.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln, xlog1py, xlogy

# --- knobs (same as on the page) ---------------------------------------
POPULATION = 60  # N, balls in the urn
MARKED = 20      # K, how many of them are marked
SAMPLE = 15      # n, balls drawn without putting any back
DRAWS = 4000     # repeated samples
SEED = 3


def log_choose(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def hypergeometric_pmf(k, N, K, n):
    """Samples with k marked balls divided by all samples: C(K, k) C(N-K, n-k) / C(N, n)."""
    pmf = np.zeros(len(k))
    possible = (k >= max(0, n + K - N)) & (k <= min(n, K))
    j = k[possible]
    pmf[possible] = np.exp(log_choose(K, j) + log_choose(N - K, n - j) - log_choose(N, n))
    return pmf


def binomial_pmf(k, n, p):
    return np.exp(log_choose(n, k) + xlogy(k, p) + xlog1py(n - k, -p))


# --- compute ------------------------------------------------------------
N = POPULATION
K, n = min(MARKED, N), min(SAMPLE, N)   # you cannot mark or draw more balls than there are
rng = np.random.default_rng(SEED)

# Sorting random keys shuffles the urn; the first n balls are the sample. Balls 0 … K-1 are marked.
samples = np.argsort(rng.random((DRAWS, N)), axis=1)[:, :n]
counts = (samples < K).sum(axis=1)
last = counts[-1]

k = np.arange(n + 1)
exact = hypergeometric_pmf(k, N, K, n)
with_replacement = binomial_pmf(k, n, K / N)
simulated = np.bincount(counts, minlength=n + 1) / DRAWS

correction = (N - n) / (N - 1)          # finite population correction
sd_binomial = np.sqrt(n * K / N * (1 - K / N))
p_value = exact[k >= last].sum()        # Fisher's one-sided exact test

# Capture-recapture: K tagged animals, n caught later, `counts` of those carry a tag. How large is N?
lincoln_petersen = K * n / last if last else np.inf
chapman = (K + 1) * (n + 1) / (counts + 1) - 1

# --- draw ---------------------------------------------------------------
fig, (urn, ax) = plt.subplots(2, 1, figsize=(9, 7), height_ratios=[1, 1.7], layout="constrained")
columns = int(np.ceil(np.sqrt(N * 4)))
place = rng.permutation(N)              # where each ball lies in the picture
x, y = place % columns, -(place // columns)
size = (0.6 * 72 * min(8.5 / columns, 2.2 / (abs(y).max() + 1)))**2
drawn = np.isin(np.arange(N), samples[-1])
urn.scatter(x[:K], y[:K], s=size, color="C1", label=f"marked ({K})")
urn.scatter(x[K:], y[K:], s=size, color="0.82", label=f"unmarked ({N - K})")
urn.scatter(x[drawn], y[drawn], s=1.5 * size, facecolor="none", edgecolor="k", lw=1.6,
            label=f"last sample ({n})")
urn.set(xlim=(-0.8, columns - 0.2), ylim=(y.min() - 0.8, 0.8))
urn.set_axis_off()
urn.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncols=3, markerscale=min(1, 8 / np.sqrt(size)))

ax.bar(k, exact, 0.62, color="C0", label="hypergeometric (without replacement)")
tail = k >= last
ax.bar(k[tail], exact[tail], 0.62, color="C3", label=f"tail k ≥ {last}: p-value {p_value:.3f}")
ax.plot(k, with_replacement, "C1.-", label="binomial (with replacement)")
ax.plot(k, simulated, "k.", ms=7, label=f"simulated ({DRAWS} samples)")
ax.set(xlabel="k = marked items in the sample", ylabel="probability", xlim=(-0.8, n + 0.8))
ax.xaxis.get_major_locator().set_params(integer=True)
ax.legend()

print(f"N = {N}, K = {K}, n = {n}")
print(f"mean n K / N             {n * K / N:.2f}   simulated {counts.mean():.2f}")
print(f"sd, hypergeometric       {sd_binomial * np.sqrt(correction):.3f}  simulated {counts.std():.3f}")
print(f"sd, binomial             {sd_binomial:.3f}")
print(f"correction (N-n)/(N-1)   {correction:.3f}")
print(f"last draw                k = {last}, p-value P(X >= {last}) = {p_value:.4f}")
print(f"N estimated from it      Lincoln-Petersen {lincoln_petersen:.0f}, Chapman {chapman[-1]:.0f}")
print(f"mean Chapman estimate    {chapman.mean():.1f}   (true N = {N})")
plt.show()
