"""Eigenvalue algorithms: power iteration, the QR algorithm and Lanczos.

Runs power iteration and the (shifted) QR algorithm on a 6x6 matrix with known
eigenvalues, and Lanczos on a 200x200 matrix with four outlying eigenvalues.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
RATIO = 0.9         # lambda_2 / lambda_1 (0.5 to 0.99): close to 1 = hard to separate
SHIFTS = False      # Wilkinson shifts + deflation in the QR algorithm
SHOW_STEP = 40      # QR steps shown in the heat map (0 to 40)
SEED = 19
STEPS = 40
LANCZOS_STEPS = 30

rng = np.random.default_rng(SEED)
n = 6


def off_diagonal_norm(A):
    """Size of everything below the diagonal. Zero means: the diagonal holds the eigenvalues."""
    return np.linalg.norm(np.tril(A, -1))


def power_iteration(A, v, q1):
    """Multiply by A again and again. Returns the sine of the angle between v and the top eigenvector q1."""
    angles = []
    for _ in range(STEPS + 1):
        angles.append(np.linalg.norm(v - (v @ q1) * q1))   # the part of v that is not along q1
        v = A @ v
        v /= np.linalg.norm(v)
    return np.array(angles)


def wilkinson_shift(A):
    """The eigenvalue of the bottom-right 2x2 block that is closer to the last diagonal entry."""
    a, b, c = A[-2, -2], A[-1, -2], A[-1, -1]
    d = (a - c) / 2
    return c - (1 if d >= 0 else -1) * b**2 / (abs(d) + np.hypot(d, b))


def qr_algorithm(A, shifts):
    """A = QR, then multiply back in reverse order: RQ. Returns all iterates and the number deflated."""
    A = A.copy()
    iterates, deflated, m = [A.copy()], [0], n             # m = size of the block still being worked on
    for _ in range(STEPS):
        if shifts:                                         # drop rows whose neighbour entry has vanished
            while m > 1 and abs(A[m - 1, m - 2]) < 1e-14 * (abs(A[m - 1, m - 1]) + abs(A[m - 2, m - 2])):
                m -= 1
        if m > 1:
            block = A[:m, :m]
            mu = wilkinson_shift(block) if shifts else 0.0
            Q = np.eye(n)
            Q[:m, :m] = np.linalg.qr(block - mu * np.eye(m))[0]
            A = Q.T @ A @ Q                                # the same as RQ + mu*I: eigenvalues do not change
        iterates.append(A.copy())
        deflated.append(n - m)
    return iterates, deflated


def lanczos(multiply_by_A, size, steps):
    """Build a small tridiagonal T from products A*v; its eigenvalues (Ritz values) approximate those of A."""
    v = rng.normal(size=size)
    V, alpha, beta, ritz = [v / np.linalg.norm(v)], [], [], []
    for _ in range(steps):
        w = multiply_by_A(V[-1])
        alpha.append(w @ V[-1])
        for u in V:                                        # full reorthogonalisation against rounding errors
            w = w - (w @ u) * u
        ritz.append(np.linalg.eigvalsh(np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)))
        beta.append(np.linalg.norm(w))
        V.append(w / beta[-1])
    return ritz


# --- compute ------------------------------------------------------------
eigenvalues = np.array([8, 8 * RATIO, 3, 2, 1, 0.5])
Q0 = np.linalg.qr(rng.normal(size=(n, n)))[0]              # random orthonormal eigenvectors
A = Q0 @ np.diag(eigenvalues) @ Q0.T
start = rng.normal(size=n)
power_error = power_iteration(A, start / np.linalg.norm(start), Q0[:, 0])
iterates, deflated = qr_algorithm(A, SHIFTS)
qr_error = np.array([off_diagonal_norm(M) for M in iterates])

outliers = np.array([1.25, 1.5, 1.8, 2.2])
big = np.r_[np.linspace(0, 1, 196), outliers]              # a diagonal matrix: A*v is just big * v
ritz = lanczos(lambda v: big * v, len(big), LANCZOS_STEPS)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["matrix", "error"], ["lanczos", "lanczos"]], figsize=(9.5, 8),
                             layout="constrained")
shown = iterates[SHOW_STEP]
image = ax["matrix"].imshow(np.log10(abs(shown) + 1e-17), vmin=-16, vmax=1)
fig.colorbar(image, ax=ax["matrix"], shrink=0.8, label=r"$\log_{10}|a_{ij}|$")
for i in range(n):
    ax["matrix"].text(i, i, f"{shown[i, i]:.4f}", ha="center", va="center", fontsize=8.5, color="white")
ax["matrix"].set(title=f"matrix after {SHOW_STEP} QR steps", xticks=[], yticks=[])
ax["matrix"].grid(False)

k = np.arange(STEPS + 1)
ax["error"].semilogy(k, np.maximum(qr_error, 1e-16),
                     label="QR: off-diagonal norm" + (" (shifted)" if SHIFTS else ""))
ax["error"].semilogy(k, np.maximum(power_error, 1e-16), label="power iteration: sin(angle to $q_1$)")
ax["error"].semilogy(k, RATIO**k, "--", color="0.5", label=r"$(\lambda_2/\lambda_1)^k$")
ax["error"].axvline(SHOW_STEP, color="k", ls=":", lw=1)
ax["error"].set(title="error of the two iterations", xlabel="iteration k", ylim=(5e-17, 50))
ax["error"].legend(loc="center")

steps = np.concatenate([np.full(len(r), i) for i, r in enumerate(ritz, 1)])
values = np.concatenate(ritz)
hit = abs(values[:, None] - outliers).min(1) < 1e-4
ax["lanczos"].axhspan(0, 1, color="0.9", label="196 eigenvalues of A fill this band")
for i, v in enumerate(outliers):
    ax["lanczos"].axhline(v, color="0.5", ls=":", lw=1, label=None if i else "4 outlying eigenvalues of A")
ax["lanczos"].scatter(steps[~hit], values[~hit], s=9, color="C6", label="Ritz value")
ax["lanczos"].scatter(steps[hit], values[hit], s=16, color="C2",
                      label="Ritz value that matches an outlier to 4 digits")
ax["lanczos"].set(title="Lanczos on a 200×200 matrix", xlabel="Lanczos step", ylabel="eigenvalue",
                  ylim=(-0.1, 3.1))
ax["lanczos"].legend(loc="upper left", ncols=2)

first_hit = [next((i for i, r in enumerate(ritz, 1) if abs(r - v).min() < 1e-4), None) for v in outliers]
print(f"true eigenvalues       {np.round(eigenvalues, 3)}")
print(f"diagonal after {SHOW_STEP:>2} steps {np.sort(np.diag(shown))[::-1].round(3)}")
print(f"off-diagonal norm      {qr_error[SHOW_STEP]:.2g}")
if SHIFTS:
    print(f"eigenvalues deflated   {deflated[SHOW_STEP]} of {n - 1}")
    print(f"last one after         {deflated.index(max(deflated))} steps")
print(f"power-iteration error  {power_error[SHOW_STEP]:.2g}")
print(f"Lanczos finds {outliers} at steps {first_hit}")
plt.show()
