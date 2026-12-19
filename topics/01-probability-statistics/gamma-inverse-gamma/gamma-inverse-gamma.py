"""Gamma & inverse-gamma: waiting for the k-th event, and beliefs about a variance.

Adds up exponential gaps to get gamma-distributed waiting times (or their inverses), then
updates an inverse-gamma prior on the variance of normal data.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammainccinv, gammaln

# --- knobs (same as on the page) ---------------------------------------
K = 3             # events to wait for = gamma shape
THETA = 1.0       # mean gap between events = gamma scale
VIEW = "T"        # T (waiting time, gamma), 1/T (inverse-gamma)
WAITS = 5000
N_OBS = 10        # observations from N(0, 4) for the variance posterior
SEED = 4

PRIOR = (3, 4)    # shape a0 and scale b0 of the inverse-gamma prior
TRUE_VARIANCE = 4


def gamma_pdf(x, k, theta):
    return np.exp((k - 1) * np.log(x) - x / theta - gammaln(k) - k * np.log(theta))


def inverse_gamma_pdf(y, a, b):
    """The gamma density after the substitution y = 1/x."""
    return np.exp(a * np.log(b) - gammaln(a) - (a + 1) * np.log(y) - b / y)


def inverse_gamma_quantile(q, a, b):
    """P(1/T <= y) = P(T >= 1/y), so invert the upper tail of the gamma."""
    return b / gammainccinv(a, q)


# --- compute: waiting times ---------------------------------------------
rng = np.random.default_rng(SEED)
events = np.cumsum(rng.exponential(THETA, (WAITS, K)), axis=1)    # event times, one process per row
T = events[:, -1]

if VIEW == "T":
    values, pdf, color = T, lambda x: gamma_pdf(x, K, THETA), "C1"
    mean, sd = K * THETA, np.sqrt(K) * THETA
    right = mean + 4.5 * sd + THETA
    name = f"Gamma(k = {K}, θ = {THETA:g})"
else:
    b = 1 / THETA
    values, pdf, color = 1 / T, lambda x: inverse_gamma_pdf(x, K, b), "C6"
    mean = b / (K - 1) if K > 1 else np.inf                       # no mean for shape 1
    sd = mean / np.sqrt(K - 2) if K > 2 else np.inf               # no variance up to shape 2
    right = inverse_gamma_quantile(0.985, K, b)
    name = f"Inv-Gamma(a = {K}, b = {b:.2g})"

# --- compute: conjugate update of a variance ----------------------------
x = np.random.default_rng(SEED + 8).normal(0, np.sqrt(TRUE_VARIANCE), 100)[:N_OBS]
a0, b0 = PRIOR
a_n, b_n = a0 + N_OBS / 2, b0 + (x**2).sum() / 2    # half a count per observation, half its square
low, high = inverse_gamma_quantile(np.array([0.025, 0.975]), a_n, b_n)

# --- draw ---------------------------------------------------------------
fig, (rows, ax, post) = plt.subplots(3, 1, figsize=(8.5, 9.5), height_ratios=[2, 3, 3], layout="constrained")
for row, times in enumerate(events[-10:]):
    rows.plot([0, times[-1]], [row, row], color="0.6", lw=1)
    rows.plot(times[:-1], np.full(K - 1, row), "|", color="C0", ms=11, mew=2)
    rows.plot(times[-1], row, "o", color="C1")
rows.set(title=f"ten waits (orange dot = event number {K}, at time T)", xlabel="time", yticks=[],
         xlim=(0, None))

ax.hist(values, bins=45, range=(0, right), weights=np.full(WAITS, 45 / right / WAITS), color=color, alpha=0.4,
        label=f"{WAITS} simulated values of {VIEW}")
t = np.linspace(right / 900, right, 450)
ax.plot(t, pdf(t), color, lw=2.4, label=name)
if mean < right:
    ax.axvline(mean, color="k", ls=":", label="theoretical mean")
ax.set(xlabel="T = time of the k-th event" if VIEW == "T" else "1/T", ylabel="density", xlim=(0, right))
ax.legend()

s = np.linspace(0.01, 10, 500)
inside = (s >= low) & (s <= high)
post.plot(s, inverse_gamma_pdf(s, a0, b0), "--", color="0.5", label=f"prior Inv-Gamma({a0}, {b0})")
post.plot(s, inverse_gamma_pdf(s, a_n, b_n), "C2", lw=2.4, label=f"posterior Inv-Gamma({a_n:g}, {b_n:.1f})")
post.fill_between(s[inside], inverse_gamma_pdf(s[inside], a_n, b_n), color="C2", alpha=0.25,
                  label="95% interval")
post.axvline(TRUE_VARIANCE, color="C7", label="true variance")
if N_OBS:
    post.plot(min((x**2).mean(), 9.9), 0, "ko", clip_on=False, label="mean of x² (maximum likelihood)")
post.set(title=f"belief about the variance after {N_OBS} observations", xlabel="σ²", ylabel="density",
         xlim=(0, 10), ylim=(0, None))
post.legend()


print(f"{VIEW} ~ {name}")
print(f"  mean  theory {f'{mean:.3f}' if mean < np.inf else 'does not exist'}, simulated {values.mean():.3f}")
print(f"  sd    theory {f'{sd:.3f}' if sd < np.inf else 'infinite'}, simulated {values.std(ddof=1):.3f}")
print(f"  skewness of T = 2/sqrt(k) = {2 / np.sqrt(K):.2f}\n")
print(f"variance posterior, n = {N_OBS} (true variance {TRUE_VARIANCE})")
print(f"  mean {b_n / (a_n - 1):.3f}, 95% interval {low:.2f} to {high:.2f}")
if N_OBS:
    print(f"  maximum likelihood {(x**2).mean():.3f}")
plt.show()
