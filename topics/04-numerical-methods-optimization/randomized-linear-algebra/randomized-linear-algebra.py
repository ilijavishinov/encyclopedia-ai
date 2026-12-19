"""Randomized numerical linear algebra: a truncated SVD from a few random products.

Multiplies A by a thin random matrix, keeps the directions that come out, and
compares the resulting rank-k approximation with the best possible one.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SPECTRUM = "slow"   # slow: 1/j, fast: 0.8^(j-1), noisy: rank 10 + flat noise floor 0.1
K = 10              # target rank, 1 to 40
OVERSAMPLING = 5    # extra random directions p, 0 to 20
POWER = 0           # power iterations q, 0 to 3
DRAWS = 40          # how often the random matrix is redrawn to see the spread
SEED = 6
ROWS, COLS = 150, 100
RANKS = [2, 4, 6, 8, 10, 14, 18, 24, 30, 40]

rng = np.random.default_rng(SEED)


def make_matrix():
    """A = U diag(sigma) V' with random orthonormal U and V, so the true singular values are known."""
    j = np.arange(1, COLS + 1)
    sigma = {"slow": 1 / j, "fast": 0.8 ** (j - 1),
             "noisy": np.where(j <= 10, 1.05 - 0.05 * j, 0.1)}[SPECTRUM]
    U = np.linalg.qr(rng.normal(size=(ROWS, COLS)))[0]
    V = np.linalg.qr(rng.normal(size=(COLS, COLS)))[0]
    return U * sigma @ V.T, sigma


def randomized_svd(A, k, p, q):
    """Halko, Martinsson & Tropp: find a small basis Q that captures A, then work inside it."""
    omega = rng.normal(size=(A.shape[1], min(k + p, A.shape[1])))
    Q = np.linalg.qr(A @ omega)[0]          # each column of A @ omega is a random mix of A's columns
    for _ in range(q):                      # multiply by A A' to make the large directions stand out more
        Z = np.linalg.qr(A.T @ Q)[0]        # re-orthogonalise, or all columns turn into the top direction
        Q = np.linalg.qr(A @ Z)[0]
    B = Q.T @ A                             # small matrix, (k + p) x COLS
    U, s, Vt = np.linalg.svd(B, full_matrices=False)
    return Q @ U[:, :k], s[:k], Vt[:k]


def error_ratio(A, sigma, k, p, q):
    """Rank-k error divided by the error of the exact truncated SVD (1 = optimal)."""
    U, s, Vt = randomized_svd(A, k, p, q)
    return np.linalg.norm(A - U * s @ Vt) / np.sqrt((sigma[k:] ** 2).sum())


# --- compute ------------------------------------------------------------
A, sigma = make_matrix()
U, estimate, Vt = randomized_svd(A, K, OVERSAMPLING, POWER)
error = np.linalg.norm(A - U * estimate @ Vt)
optimal = np.sqrt((sigma[K:] ** 2).sum())
curves = {q: [error_ratio(A, sigma, k, OVERSAMPLING, q) for k in RANKS] for q in [0, 1, 2]}
spread = np.array([error_ratio(A, sigma, K, OVERSAMPLING, POWER) for _ in range(DRAWS)])

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8), layout="constrained")
index = np.arange(1, 51)
top.axvspan(0.5, K + 0.5, color="C0", alpha=0.08, lw=0)
top.semilogy(index, sigma[:50], ".-", color="0.45", label="true $\\sigma_j$")
top.semilogy(index[:K], estimate, "o", color="C0",
             label=f"randomized estimate (k = {K}, p = {OVERSAMPLING}, q = {POWER})")
top.set(title=f"singular values of a {ROWS} x {COLS} matrix, {SPECTRUM} spectrum", xlabel="index j",
        ylabel="$\\sigma_j$", xlim=(0, 51))
top.legend()

for (q, curve), color in zip(curves.items(), ["C1", "C2", "C6"]):
    bottom.plot(RANKS, curve, "o-", color=color, ms=4, label=f"q = {q}")
jitter = np.linspace(-0.4, 0.4, DRAWS)
bottom.plot(K + jitter, spread, ".", color="C0", alpha=0.6, label=f"your setting, {DRAWS} random draws")
if OVERSAMPLING >= 2:
    k = np.linspace(0.5, 41, 200)
    bottom.plot(k, np.sqrt(1 + k / (OVERSAMPLING - 1)), ":", color="C7",
                label="bound $\\sqrt{1+k/(p-1)}$ for q = 0")
bottom.axhline(1, color="0.5", ls="--", lw=1, label="optimal: exact truncated SVD")
bottom.set(title="error of the rank-k approximation", xlabel="target rank k", ylabel="error ÷ optimal",
           xlim=(0, 41), ylim=(0.95, 1.08 * min(4, max(1.3, spread.max(), *curves[0]))))
bottom.legend(ncols=2)

columns = min(K + OVERSAMPLING, COLS)
flops = 2 * (POWER + 1) * ROWS * COLS * columns + 2 * (ROWS + COLS) * columns**2
print(f"spectrum {SPECTRUM}, k = {K}, p = {OVERSAMPLING}, q = {POWER}")
print(f"sigma_{K}: true {sigma[K - 1]:.3g}, estimate {estimate[-1]:.3g}")
print(f"error {error:.3g}, optimal {optimal:.3g}, ratio {error / optimal:.3f}")
print(f"ratio over {DRAWS} draws: {spread.min():.3f} to {spread.max():.3f}, median {np.median(spread):.3f}")
print(f"flops: randomized {flops / 1e6:.2f} M, full SVD about {4 * ROWS * COLS**2 / 1e6:.2f} M")
plt.show()
