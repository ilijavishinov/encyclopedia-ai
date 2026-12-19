"""Least squares solvers: normal equations, QR and SVD.

Fits a polynomial in float32 with three hand-written solvers and compares their
coefficients with a float64 reference while the problem gets worse conditioned.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BASIS = "monomials [0, 1]"  # monomials [0, 1], monomials [-1, 1], legendre
DEGREE = 6                  # polynomial degree, 1 to 12 (p = degree + 1 columns)
NOISE = 0.02                # sd of the noise in y
SEED = 10                   # a typical draw; seed 17 is a lucky one where the normal equations look fine
N, MAX_DEGREE = 30, 12
U = 2.0**-24                # unit roundoff of float32

t = np.linspace(0, 1, N)
noise = np.random.default_rng(SEED).normal(size=N)
y = np.sin(5 * t) + 0.5 * t + NOISE * noise


def design_matrix(t, p):
    """One column per basis function."""
    x = t if BASIS == "monomials [0, 1]" else 2 * t - 1
    if BASIS == "legendre":
        return np.polynomial.legendre.legvander(x, p - 1)
    return x[:, None] ** np.arange(p)


def dot(a, b):
    """Add the products one by one, rounding each time. (a @ b may use a more precise order.)"""
    return np.cumsum(a * b)[-1] if len(a) else a.dtype.type(0)


def back_substitution(R, b):
    x = np.zeros_like(b)
    for i in reversed(range(len(b))):
        x[i] = (b[i] - dot(R[i, i + 1:], x[i + 1:])) / R[i, i]
    return x


def normal_equations(A, y):
    """Form A'A and A'y, factor A'A = LL' (Cholesky), then solve two triangular systems."""
    p = A.shape[1]
    G = np.array([[dot(A[:, i], A[:, j]) for j in range(p)] for i in range(p)])
    b = np.array([dot(A[:, i], y) for i in range(p)])
    L, positive = np.zeros_like(G), True
    for j in range(p):
        pivot = G[j, j]
        if pivot <= 0:                        # impossible in exact arithmetic: A'A has lost its meaning
            positive, pivot = False, abs(pivot) or G.dtype.type(1e-30)
        L[j, j] = np.sqrt(pivot)
        L[j + 1:, j] = G[j + 1:, j] / L[j, j]
        G[j + 1:, j + 1:] -= np.outer(L[j + 1:, j], L[j + 1:, j])
    w = back_substitution(L[::-1, ::-1], b[::-1])[::-1]   # forward substitution = the same, upside down
    return back_substitution(L.T, w), positive


def householder_qr(A, y):
    """Mirror column after column onto the axes, do the same to y, then solve R x = Q'y."""
    M, p = np.column_stack([A, y]), A.shape[1]
    for k in range(p):
        v = M[k:, k].copy()
        v[0] += np.copysign(np.sqrt(dot(v, v)), v[0])      # the sign avoids cancellation
        for j in range(k, p + 1):
            M[k:, j] -= 2 * dot(v, M[k:, j]) / dot(v, v) * v
    return back_substitution(M[:p, :p], M[:p, p])


def truncated_svd(A, y):
    """One-sided Jacobi: rotate pairs of columns until all are orthogonal. Their lengths are the
    singular values. Directions below the cutoff are dropped."""
    W, V = A.copy(), np.eye(A.shape[1], dtype=A.dtype)
    for sweep in range(30):
        rotated = False
        for a, b in zip(*np.triu_indices(W.shape[1], 1)):
            aa, bb, ab = dot(W[:, a], W[:, a]), dot(W[:, b], W[:, b]), dot(W[:, a], W[:, b])
            if abs(ab) <= 4 * U * np.sqrt(aa * bb):
                continue
            rotated = True
            z = (bb - aa) / (2 * ab)
            tan = np.copysign(1, z) / (abs(z) + np.sqrt(1 + z * z))
            cos = 1 / np.sqrt(1 + tan * tan)
            rotation = np.array([[cos, cos * tan], [-cos * tan, cos]], dtype=A.dtype)
            W[:, [a, b]], V[:, [a, b]] = W[:, [a, b]] @ rotation, V[:, [a, b]] @ rotation
        if not rotated:
            break
    s = np.sqrt(np.array([dot(w, w) for w in W.T]))
    keep = s > s.max() * len(A) * U
    x = sum(dot(W[:, k], y) / s[k]**2 * V[:, k] for k in np.flatnonzero(keep))
    return x, keep.sum()


# --- compute ------------------------------------------------------------
def relative(x, reference):
    return np.linalg.norm(x - reference) / np.linalg.norm(reference)


NAMES = ["normal equations", "Householder QR", "SVD (truncated)"]
degrees = np.arange(1, MAX_DEGREE + 1)
kappa, errors, results = [], [], {}
for d in degrees:
    A, y32 = design_matrix(t, d + 1).astype(np.float32), y.astype(np.float32)
    A64 = A.astype(float)
    reference = householder_qr(A64, y32.astype(float))     # same data, 16 digits instead of 7
    x_ne, positive = normal_equations(A, y32)
    x_qr = householder_qr(A, y32)
    x_svd, rank = truncated_svd(A, y32)
    solutions = [x.astype(float) for x in (x_ne, x_qr, x_svd)]
    kappa.append(np.linalg.cond(A64))
    errors.append([relative(x, reference) for x in solutions])
    fit = A64 @ reference
    results[d] = (solutions, [relative(A64 @ x, fit) for x in solutions], positive, rank,
                  np.linalg.norm(y32 - fit) / np.linalg.norm(fit))
kappa, errors = np.array(kappa), np.array(errors)
solutions, fit_errors, positive, rank, tan_theta = results[DEGREE]

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 8.5), height_ratios=[1, 1.2], layout="constrained")
fine = np.linspace(0, 1, 200)
to_x = (lambda t: t) if BASIS == "monomials [0, 1]" else (lambda t: 2 * t - 1)
top.plot(to_x(t), y, ".", color="0.4", ms=8, label="data")
for x, name, color, style in zip(solutions, NAMES, ["C1", "C0", "C2"], ["-", "-", "--"]):
    top.plot(to_x(fine), design_matrix(fine, DEGREE + 1) @ x, style, color=color, label=name)
margin = 0.25 * np.ptp(y) + 0.1
top.set(title=f"degree {DEGREE} fit, {BASIS}", xlabel="x", ylabel="y",
        ylim=(y.min() - margin, y.max() + margin))
top.legend()
for e, name, color in zip(errors.T, NAMES, ["C1", "C0", "C2"]):
    bottom.semilogy(degrees, np.clip(e, 1e-9, 100), "o-", ms=4, color=color, label=name)
bottom.semilogy(degrees, np.clip(U * kappa, 1e-9, 100), ":", color="C0", label="$u\\,\\kappa$ (QR, SVD guide)")
bottom.semilogy(degrees, np.clip(U * kappa**2, 1e-9, 100), ":", color="C1",
                label="$u\\,\\kappa^2$ (normal eq. guide)")
bottom.axvspan(DEGREE - 0.2, DEGREE + 0.2, color="0.5", alpha=0.2, lw=0)
bottom.axhline(1, color="0.6", lw=0.8)
bottom.set(title="relative error of the coefficients (float32)", xlabel="polynomial degree", xticks=degrees,
           ylabel="error (line at 100%)", ylim=(1e-9, 200))
bottom.legend(loc="lower right", ncols=2)

k = kappa[DEGREE - 1]
print(f"kappa(A) = {k:.3g}, kappa(A'A) = {k**2:.3g}, 1/u = {1 / U:.2g}, tan(theta) = {tan_theta:.3f}")
print("                      coefficient error   fitted-value error")
for name, e, f in zip(NAMES, errors[DEGREE - 1], fit_errors):
    print(f"{name:<22}{e:<20.1e}{f:.1e}")
print("Cholesky", "ran to the end" if positive else "broke down (negative pivot)")
print(f"SVD kept {rank} of {DEGREE + 1} directions")
plt.show()
