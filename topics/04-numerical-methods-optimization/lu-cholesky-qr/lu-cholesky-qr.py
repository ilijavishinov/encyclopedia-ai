"""LU, Cholesky and QR: solving A x = b by factoring A.

Factors a small matrix step by step, shows what is finished and what is left, and
measures how a tiny pivot ruins LU when rows are not swapped.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import SymLogNorm

# --- knobs (same as on the page) ---------------------------------------
METHOD = "LU"           # LU (no pivoting), LU pivoted, Cholesky, QR
MATRIX = "tiny pivot"   # tiny pivot, random, positive definite
N = 6                   # matrix size, 3 to 8
STEPS = 6               # elimination steps shown, 0 to N
LOG10_EPS = -8.0        # size of the tiny first pivot, 10 ** LOG10_EPS
SEED = 10


def make_matrix(kind, log10_eps):
    B = np.random.default_rng(SEED).normal(size=(N, N))
    if kind == "positive definite":
        return B @ B.T / N + np.eye(N)
    if kind == "tiny pivot":
        B[0, 0] = 10**log10_eps
    return B


def lu(A, steps, pivoting):
    """Subtract multiples of row k from the rows below. The multipliers are the entries of L."""
    U, L, order = A.copy(), np.eye(len(A)), np.arange(len(A))
    for k in range(steps):
        if pivoting:                                       # bring the largest candidate to the pivot position
            p = k + np.argmax(abs(U[k:, k]))
            U[[k, p]], order[[k, p]] = U[[p, k]], order[[p, k]]
            L[[k, p], :k] = L[[p, k], :k]
        L[k + 1:, k] = U[k + 1:, k] / U[k, k]
        U[k + 1:, k:] -= np.outer(L[k + 1:, k], U[k, k:])
        U[k + 1:, k] = 0
    return L, U, order


def cholesky(A, steps):
    """A = L L'. Half the work of LU, but only for positive definite A: pivots must stay positive."""
    rest, L = np.tril(A) + np.tril(A, -1).T, np.zeros_like(A)
    for k in range(steps):
        if rest[k, k] <= 0:
            raise ValueError(f"pivot {rest[k, k]:.3f} at step {k + 1}: A is not positive definite")
        L[k:, k] = rest[k:, k] / np.sqrt(rest[k, k])
        rest[k:, k:] -= np.outer(L[k:, k], L[k:, k])
    return L, rest


def householder(A, steps):
    """A = Q R. Each step mirrors column k onto the axis, which makes zeros without any division."""
    R, Q = A.copy(), np.eye(len(A))
    for k in range(steps):
        v = R[k:, k].copy()
        v[0] += np.copysign(np.linalg.norm(v), v[0])
        R[k:, k:] -= np.outer(2 * v / (v @ v), v @ R[k:, k:])
        Q[:, k:] -= np.outer(Q[:, k:] @ v, 2 * v / (v @ v))
        R[k + 1:, k] = 0
    return Q, R


def factor(A, method, steps):
    """Left factor, right factor, row order, so that A[order] = left @ right when all steps are done."""
    if method == "Cholesky":
        L, rest = cholesky(A, steps)
        return L, np.vstack([L.T[:steps], rest[steps:]]), np.arange(len(A))
    if method == "QR":
        return *householder(A, steps), np.arange(len(A))
    return lu(A, steps, pivoting=method == "LU pivoted")


def solve(A, b, method):
    """Two easy systems instead of a hard one: left z = b, then right x = z from the bottom up."""
    left, right, order = factor(A, method, len(A))
    z = left.T @ b if method == "QR" else np.zeros(len(b))
    if method != "QR":
        for i in range(len(b)):
            z[i] = (b[order][i] - left[i, :i] @ z[:i]) / left[i, i]
    x = np.zeros(len(b))
    for i in reversed(range(len(b))):
        x[i] = (z[i] - right[i, i + 1:] @ x[i + 1:]) / right[i, i]
    return x


def solve_error(A, method):
    """b is built so that the exact solution is a vector of ones."""
    return np.sqrt(np.mean((solve(A, A.sum(1), method) - 1) ** 2))


# --- compute ------------------------------------------------------------
A = make_matrix(MATRIX, LOG10_EPS)
failure, done = "", min(STEPS, N)
try:
    left, right, order = factor(A, METHOD, done)
except ValueError as problem:                               # show the steps before Cholesky broke down
    failure, done = str(problem), int(str(problem).split("step ")[1].split(":")[0]) - 1
    left, right, order = factor(A, METHOD, done)

sweep = np.linspace(-15, 0, 31)
family = [make_matrix("tiny pivot", e) for e in sweep]
errors = {m: [max(solve_error(B, m), 1e-17) for B in family] for m in ["LU", "LU pivoted", "QR"]}
floor = [2.0**-53 * np.linalg.cond(B) for B in family]      # unit roundoff times condition number

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["left", "right", "rest"], ["error"] * 3], figsize=(9.5, 7.5),
                             layout="constrained")
blank = np.full((N, N), np.nan)
L_shown, R_shown, rest = left.copy(), blank.copy(), blank.copy()
R_shown[:done] = np.where(np.triu(np.ones((N, N)))[:done] == 1, right[:done], np.nan)
rest[done:, done:] = right[done:, done:]
if METHOD != "QR":                                          # zeros and columns that are not computed yet
    L_shown[np.triu(np.ones((N, N)), 1) == 1] = np.nan
    L_shown[:, done:] = np.where(np.eye(N)[:, done:] == 1, L_shown[:, done:], np.nan)
    if METHOD == "Cholesky":
        L_shown[:, done:] = np.nan
largest = abs(A).max()
norm = SymLogNorm(0.1 * largest, vmin=-10 * largest, vmax=10 * largest)
names = {"LU": "LU", "LU pivoted": "LU", "Cholesky": ["L", "L'"], "QR": "QR"}[METHOD]
titles = [names[0], f"{names[1]} (finished rows)",
          "still to process" if done < N else "nothing left to process"]
for key, M, title in zip(["left", "right", "rest"], [L_shown, R_shown, rest], titles):
    image = ax[key].imshow(M, cmap="RdBu_r", norm=norm)
    ax[key].set(title=title, xticks=[], yticks=[], facecolor="0.93")
    ax[key].grid(False)
    for (i, j), v in np.ndenumerate(M):
        if np.isfinite(v):
            label = f"{v:.0e}".replace("e+0", "e").replace("e+", "e") if abs(v) >= 100 else f"{v:.1f}"
            ax[key].text(j, i, label, ha="center", va="center", fontsize=7.5,
                         color="white" if abs(v) > 2 * largest else "k")
fig.colorbar(image, ax=ax["rest"], label="entry (colour saturates at 10 max|A|)", shrink=0.85)
for name, label, style in [("LU", "LU, no pivoting", "C1-"), ("LU pivoted", "LU, partial pivoting", "C0-"),
                           ("QR", "Householder QR", "C2--")]:
    ax["error"].loglog(10**sweep, errors[name], style, lw=2.2, label=label)
ax["error"].loglog(10**sweep, floor, ":", color="0.5", label="$u\\,\\kappa(A)$, best possible")
if MATRIX == "tiny pivot":
    ax["error"].axvline(10**LOG10_EPS, color="k", ls=":", lw=1)
ax["error"].set(title="error of the solution when the first pivot is tiny",
                xlabel="first pivot $\\varepsilon$", ylabel="rms error of x")
ax["error"].legend(loc="upper right")

print(f"{METHOD} on a {N} x {N} matrix ({MATRIX}), kappa(A) = {np.linalg.cond(A):.3g}")
print("flops               about {:.0f}".format({"Cholesky": 1 / 3, "QR": 4 / 3}.get(METHOD, 2 / 3) * N**3))
if failure:
    print(f"stopped: {failure}")
else:
    left, right, order = factor(A, METHOD, N)
    print(f"growth factor       {abs(left if METHOD == 'Cholesky' else right).max() / largest:.3g}")
    residual = np.linalg.norm(left @ right - A[order], np.inf) / np.linalg.norm(A, np.inf)
    print(f"|PA - LU| / |A|     {residual:.1e}")
    print(f"error of x          {solve_error(A, METHOD):.1e}")
plt.show()
