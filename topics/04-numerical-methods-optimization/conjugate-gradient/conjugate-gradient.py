"""Conjugate gradient: solving A x = b with matrix-vector products only.

Compares conjugate gradients with steepest descent on a 2-D bowl, where the
paths can be drawn, and on a system with 200 unknowns.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
KAPPA = 1000            # condition number of the large system, about 3 to 10000
SPECTRUM = "uniform"    # uniform, geometric, clusters: how the eigenvalues are spread over [1, KAPPA]
START = (-2.5, 1.6)     # starting point in the 2-D plot
SEED = 4
N, MAX_ITER = 200, 300


def conjugate_gradient(A_times, b, x, steps):
    """Each new direction p is the residual made A-conjugate to the previous direction."""
    r = b - A_times(x)                 # residual = downhill direction of the bowl
    p = r.copy()
    path, directions = [x], []
    for _ in range(steps):
        rr = r @ r
        if rr < 1e-30:
            break
        Ap = A_times(p)
        alpha = rr / (p @ Ap)          # exact minimum along p
        x = x + alpha * p
        r = r - alpha * Ap
        directions.append(p)
        p = r + (r @ r) / rr * p       # beta = |new r|^2 / |old r|^2 keeps p conjugate
        path.append(x)
    return np.array(path), directions


def steepest_descent(A_times, b, x, steps):
    path = [x]
    for _ in range(steps):
        r = b - A_times(x)
        if r @ r < 1e-30:
            break
        x = x + (r @ r) / (r @ A_times(r)) * r
        path.append(x)
    return np.array(path)


def first_below(values, tolerance):
    hit = np.flatnonzero(values < tolerance)
    return str(hit[0]) if len(hit) else f"> {len(values) - 1}"


# --- 2-D system: A is a rotated diag(1, 8) --------------------------------
c, s = np.cos(0.5), np.sin(0.5)
rotation = np.array([[c, -s], [s, c]])
A2 = rotation @ np.diag([1, 8]) @ rotation.T
solution = np.array([0.5, 0.3])
start = np.array(START, dtype=float)
cg2, (p0, p1) = conjugate_gradient(lambda v: A2 @ v, A2 @ solution, start, 2)
sd2 = steepest_descent(lambda v: A2 @ v, A2 @ solution, start, 80)

# --- system with N unknowns ----------------------------------------------
# CG only feels the eigenvalues of A, not its eigenvectors, so a diagonal A loses no generality
rng = np.random.default_rng(SEED)
b = rng.normal(size=N)
u = np.arange(N) / (N - 1)
eigenvalues = {
    "uniform": 1 + (KAPPA - 1) * u,
    "geometric": KAPPA**u,
    "clusters": KAPPA ** (np.arange(N) * 4 // N / 3) * (1 + 0.02 * (rng.uniform(size=N) - 0.5)),
}[SPECTRUM]


def energy_error(path):
    """||x - x*||_A, relative to the start: the quantity that CG makes as small as possible."""
    e = np.sqrt(((path - b / eigenvalues) ** 2 * eigenvalues).sum(1))
    return e / e[0]


cg = energy_error(conjugate_gradient(lambda v: eigenvalues * v, b, np.zeros(N), MAX_ITER)[0])
sd = energy_error(steepest_descent(lambda v: eigenvalues * v, b, np.zeros(N), MAX_ITER))
rate = (np.sqrt(KAPPA) - 1) / (np.sqrt(KAPPA) + 1)
bound_steps = int(np.ceil(np.log(0.5e-8) / np.log(rate)))

# --- draw ---------------------------------------------------------------
sd2_steps = first_below(np.linalg.norm(sd2 - solution, axis=1), 1e-8)
fig, (left, right) = plt.subplots(2, 1, figsize=(8, 9), height_ratios=[1.2, 1], layout="constrained")
X, Y = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-2, 2, 150))
e = np.stack([X - solution[0], Y - solution[1]], -1)
bowl = 0.5 * np.einsum("...i,ij,...j", e, A2, e)       # phi(x) - phi(solution)
left.contour(X, Y, np.log(bowl + 1e-9), levels=np.linspace(-4, 3.5, 12), colors="0.75", linewidths=0.8,
             linestyles="-")
left.plot(*sd2.T, ".-", color="C3", label=f"steepest descent ({sd2_steps} steps to 1e-8)")
left.plot(*cg2.T, "o-", color="C0", lw=2.4, label="conjugate gradient (2 steps)")
left.plot(*solution, "kx", ms=9, mew=2, label="solution")
left.set(title="2 unknowns, $\\kappa$ = 8", xlabel="$x_1$", ylabel="$x_2$", aspect="equal", xlim=(-3, 3),
         ylim=(-2, 2))
left.grid(False)
left.legend(loc="lower left")

steps = np.arange(MAX_ITER + 1)
right.semilogy(cg, color="C0", lw=2.2, label="conjugate gradient")
right.semilogy(steps, 2 * rate**steps, "--", color="C0", lw=1.2,
               label="CG bound $2\\,((\\sqrt{\\kappa}-1)/(\\sqrt{\\kappa}+1))^k$")
right.semilogy(sd, color="C3", lw=2.2, label="steepest descent")
right.set(title=f"{N} unknowns, $\\kappa$ = {KAPPA:g}, {SPECTRUM} spectrum",
          xlabel="iteration k (products with A)",
          ylabel="relative error in the A-norm", ylim=(1e-12, 5), xlim=(0, MAX_ITER))
right.legend(loc="best")

print(f"2-D: p0'A p1 = {p0 @ A2 @ p1:.1e} (conjugate), p0'p1 = {p0 @ p1:.3f} (not orthogonal)")
print(f"2-D: error after 2 CG steps {np.linalg.norm(cg2[-1] - solution):.1e}")
print(f"n = {N}, kappa = {KAPPA:g} ({SPECTRUM}), sqrt(kappa) = {np.sqrt(KAPPA):.1f}")
print(f"iterations to 1e-8: CG {first_below(cg, 1e-8)}, steepest descent {first_below(sd, 1e-8)}, "
      f"CG bound {bound_steps}")
print(f"error after {len(sd) - 1} iterations of steepest descent: {sd[-1]:.2g}")
plt.show()
