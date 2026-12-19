"""Compressed sensing: recover a sparse signal from a few random measurements.

A mixture of a few cosine waves is measured at random times and reconstructed
with L1 (basis pursuit), a greedy method, or least squares.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
M = 36              # number of measurements (6 to 128)
K = 5               # number of waves in the signal
SAMPLING = "rand"   # when to measure: "rand" or "even"
NOISE = 0.0         # measurement noise relative to the signal
METHOD = "l1"       # reconstruction shown: "l1", "omp" or "l2"
TRIALS = 20         # random signals per point of the success curve (0 = skip)
SEED = 3

N = 128             # signal length = number of possible waves
rng = np.random.default_rng(SEED)
t, j = np.arange(N)[:, None], np.arange(N)[None, :]
WAVES = np.sqrt(np.where(j == 0, 1, 2) / N) * np.cos(np.pi * (t + 0.5) * j / N)   # orthonormal, column = wave


def make_problem(m, k):
    """Returns the true coefficients, the measured times and the measurements."""
    s = np.zeros(N)
    s[rng.choice(np.arange(1, N), k, replace=False)] = rng.choice([-1, 1], k) * rng.uniform(0.5, 1.5, k)
    signal = WAVES @ s
    if SAMPLING == "rand":
        times = np.sort(rng.choice(N, m, replace=False))
    else:
        times = np.floor((np.arange(m) + 0.5) * N / m).astype(int)
    sigma = NOISE * np.sqrt(np.mean(signal**2))
    return s, times, signal[times] + sigma * rng.normal(size=m), sigma


def l1(A, y, sigma, iterations=500, tau=0.15):
    """Basis pursuit with ADMM: min |s|_1 subject to |A s - y| <= eps. The rows of A are orthonormal."""
    eps = sigma * np.sqrt(len(y))
    z, u = np.zeros(N), np.zeros(N)
    for _ in range(iterations):
        v = z - u
        r = A @ v - y
        x = v - A.T @ r * max(0, 1 - eps / max(np.linalg.norm(r), 1e-12))   # nearest point that fits the data
        new = np.sign(x + u) * np.maximum(np.abs(x + u) - tau, 0)           # soft threshold: makes it sparse
        u += x - new
        change = np.abs(new - z).sum() + np.abs(x - new).sum()
        z = new
        if change < 1e-4:
            break
    return z


def omp(A, y, sigma):
    """Greedy: add the wave that explains most of the remainder, then refit all chosen waves."""
    chosen, coef, r = [], np.zeros(0), y
    size = np.linalg.norm(A, axis=0) + 1e-9
    while len(chosen) < min(len(y) - 1, 60) and np.linalg.norm(r) > max(1e-6, sigma * np.sqrt(len(y))):
        score = np.abs(A.T @ r) / size
        score[chosen] = -1
        chosen.append(int(np.argmax(score)))
        coef = np.linalg.lstsq(A[:, chosen], y, rcond=None)[0]
        r = y - A[:, chosen] @ coef
    s = np.zeros(N)
    s[chosen] = coef
    return s


def l2(A, y, sigma):
    return A.T @ y       # smallest sum of squares that fits the data


METHODS = {"l1": l1, "omp": omp, "l2": l2}


def relative_error(estimate, truth):
    return np.linalg.norm(estimate - truth) / np.linalg.norm(truth)


def gaussian_threshold(k):
    """Number of Gaussian measurements at which L1 recovery flips from failure to success."""
    tau = np.linspace(0.05, 4, 400)
    tail = 2 * ((1 + tau**2) * norm.sf(tau) - tau * norm.pdf(tau))
    return (k * (1 + tau**2) + (N - k) * tail).min()


# --- compute ------------------------------------------------------------
truth, times, y, sigma = make_problem(M, K)
found = METHODS[METHOD](WAVES[times], y, sigma)
ms = np.minimum(np.arange(8, 135, 6), N)
success = {"l1": np.zeros(len(ms)), "omp": np.zeros(len(ms))}
for i, m in enumerate(ms):
    for _ in range(TRIALS):
        s, where, data, sd = make_problem(m, K)
        for name in success:
            error = relative_error(METHODS[name](WAVES[where], data, sd), s)
            success[name][i] += (error < max(0.02, NOISE)) / TRIALS

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(8.5, 8.5), layout="constrained")
ax[0].plot(WAVES @ truth, color="0.75", lw=6, label="true signal")
ax[0].plot(WAVES @ found, color="C0", lw=1.8, label=f"reconstruction ({METHOD})")
ax[0].plot(times, y, "o", color="C1", ms=5, label=f"{M} measurements")
ax[0].set(xlabel="time", ylabel="signal", ylim=np.array([-1.1, 1.6]) * np.abs(WAVES @ truth).max())
ax[0].legend(ncols=3, loc="upper center")
used = np.abs(found) > 1e-3
ax[1].vlines(np.flatnonzero(used), 0, found[used], color="C0", lw=2.5, label="recovered coefficients")
real = truth != 0
ax[1].scatter(np.flatnonzero(real), truth[real], s=60, facecolors="none", edgecolors="k", label="true coefficients")
ax[1].axhline(0, color="0.6", lw=0.8)
ax[1].set(xlabel="wave number (slow to fast)", ylabel="coefficient", ylim=(-1.8, 2.5), xlim=(-2, N))
ax[1].legend(ncols=2, loc="upper center")
if TRIALS:
    ax[2].plot(ms, success["omp"], "o-", color="C3", ms=4, label="greedy (OMP)")
    ax[2].plot(ms, success["l1"], "o-", color="C0", ms=4, label="L1")
ax[2].axvline(gaussian_threshold(K), color="C2", ls="--", label="theory for L1, Gaussian measurements")
ax[2].axvline(M, color="k", ls=":", label="your m")
ax[2].set(xlabel="number of measurements m", ylabel="success rate", ylim=(0, 1.05))
ax[2].legend(loc="lower right")

print(f"relative error {relative_error(found, truth):.2%}, waves used {(np.abs(found) > 0.01).sum()}, true {K}")
print(f"sum of |coefficients|: found {np.abs(found).sum():.2f}, true {np.abs(truth).sum():.2f}")
print(f"measurements needed in theory (L1) about {gaussian_threshold(K):.0f}")
for name, rate in success.items():
    print(f"success rate {name:<4}", " ".join(f"{m}:{r:.2f}" for m, r in zip(ms[:12], rate)))
plt.show()
