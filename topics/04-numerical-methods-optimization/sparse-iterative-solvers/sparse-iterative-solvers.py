"""Sparse matrices & iterative solvers: Jacobi, Gauss-Seidel, GMRES and ILU(0).

Solves a convection-diffusion problem on a grid. The matrix has only 5 nonzeros per
row, and the solvers use it through products and sweeps, never as a full table.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
M = 24                  # grid M x M, so n = M * M unknowns (8 to 40)
BETA = 0                # convection strength, 0 to 80 (0 = symmetric Poisson problem)
RESTART = 20            # GMRES forgets its basis after this many steps (5 to 60)
SHOW = "GMRES + ILU(0)"  # solution in the last panel: Jacobi, Gauss-Seidel, GMRES, GMRES + ILU(0)
MAX_ITER = 300
TOLERANCE = 1e-6

# equation at each grid point: CENTER u + WEST u_left + EAST u_right + SOUTH u_below + NORTH u_above = b
step = 1 / (M + 1)
CENTER = 4 + 2 * BETA * step
WEST = SOUTH = -1 - BETA * step     # upwind side: the flow brings heat from the lower left
EAST = NORTH = -1.0
place = np.arange(1, M + 1) * step
b = 50 * step**2 * ((place - 0.3)**2 + (place[:, None] - 0.3)**2 < 0.02)     # heat source, rows = y


def times_A(u):
    """Matrix-vector product with the 5 stored coefficients: O(n) work instead of O(n^2)."""
    p = np.pad(u, 1)                # zeros outside the grid (boundary condition)
    return CENTER * u + WEST * p[1:-1, :-2] + EAST * p[1:-1, 2:] + SOUTH * p[:-2, 1:-1] + NORTH * p[2:, 1:-1]


def sweep_up(rhs, diagonal):
    """Solve (diagonal + WEST + SOUTH part) u = rhs point by point: both neighbours are already known."""
    u = np.zeros((M + 1, M + 1)).tolist()                       # index 0 = boundary
    rhs, diagonal = rhs.tolist(), diagonal.tolist()             # plain lists are faster in a Python loop
    for i in range(M):
        for j in range(M):
            u[i + 1][j + 1] = (rhs[i][j] - WEST * u[i + 1][j] - SOUTH * u[i][j + 1]) / diagonal[i][j]
    return np.array(u)[1:, 1:]


def sweep_down(rhs, diagonal):
    """The same from the other corner, for (diagonal + EAST + NORTH part) u = rhs."""
    u = np.zeros((M + 1, M + 1)).tolist()
    rhs, diagonal = rhs.tolist(), diagonal.tolist()
    for i in reversed(range(M)):
        for j in reversed(range(M)):
            u[i][j] = (rhs[i][j] - EAST * u[i][j + 1] - NORTH * u[i + 1][j]) / diagonal[i][j]
    return np.array(u)[:-1, :-1]


def relative_residual(u):
    return np.linalg.norm(b - times_A(u)) / np.linalg.norm(b)


def jacobi():
    """Every point solves its own equation with the old values of its neighbours."""
    u, history = np.zeros((M, M)), [1.0]
    for _ in range(MAX_ITER):
        u = u + (b - times_A(u)) / CENTER
        history.append(relative_residual(u))
    return u, history


def gauss_seidel():
    """The same in reading order, using each new value at once: (CENTER + WEST + SOUTH) du = residual."""
    u, history = np.zeros((M, M)), [1.0]
    for _ in range(MAX_ITER):
        u = u + sweep_up(b - times_A(u), np.full((M, M), CENTER))
        history.append(relative_residual(u))
    return u, history


def ilu0():
    """Incomplete LU: eliminate, but keep only entries where A has one. Returns r -> (LU)^-1 r."""
    d = np.full((M, M), CENTER)
    for i in range(M):
        for j in range(M):
            d[i, j] -= (WEST * EAST / d[i, j - 1] if j else 0) + (SOUTH * NORTH / d[i - 1, j] if i else 0)
    return lambda r: sweep_down(d * sweep_up(r, d), d)


def gmres(precondition=lambda r: r):
    """Smallest residual within the span of all products with A so far, restarted to save memory."""
    u, history = np.zeros((M, M)), [1.0]
    while len(history) <= MAX_ITER and history[-1] > 1e-12:
        r = b - times_A(u)
        size = np.linalg.norm(r)
        V, Z, H = [r / size], [], np.zeros((RESTART + 1, RESTART))
        for j in range(min(RESTART, MAX_ITER + 1 - len(history))):
            Z.append(precondition(V[j]))
            w = times_A(Z[j])                                   # the only product with A in this step
            for i, v in enumerate(V):                           # Arnoldi: make w orthogonal to the basis
                H[i, j] = np.sum(w * v)
                w = w - H[i, j] * v
            H[j + 1, j] = np.linalg.norm(w)
            V.append(w / (H[j + 1, j] or 1))
            target = np.r_[size, np.zeros(j + 1)]               # small least squares problem for the residual
            small = H[:j + 2, :j + 1]
            y = np.linalg.lstsq(small, target, rcond=None)[0]
            history.append(np.linalg.norm(target - small @ y) / np.linalg.norm(b))
            if history[-1] < 1e-12:
                break
        u = u + sum(c * z for c, z in zip(y, Z))
    return u, history


# --- compute ------------------------------------------------------------
results = {"Jacobi": jacobi(), "Gauss-Seidel": gauss_seidel(), "GMRES": gmres(),
           "GMRES + ILU(0)": gmres(ilu0())}
n, nonzeros = M * M, 5 * M * M - 4 * M

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["residual", "residual"], ["pattern", "solution"]], figsize=(9, 8.5),
                             height_ratios=[1, 1.25], layout="constrained")
for (name, (_, history)), color in zip(results.items(), ["C3", "C1", "C6", "C0"]):
    ax["residual"].semilogy(history, color=color, lw=2.2, label=name)
ax["residual"].axhline(TOLERANCE, color="0.5", ls="--", lw=1, label=f"tolerance {TOLERANCE:g}")
ax["residual"].set(title=f"{M} x {M} grid, $\\beta$ = {BETA}", xlabel="iterations (= products with A)",
                   ylabel="relative residual", xlim=(0, MAX_ITER), ylim=(1e-12, 1e3))
ax["residual"].legend(loc="upper center", ncols=5)
k = np.arange(n)
for offset, exists in [(0, k >= 0), (-1, k % M > 0), (1, k % M < M - 1), (-M, k >= M), (M, k < n - M)]:
    ax["pattern"].plot(k[exists] + offset, k[exists], "s", color="C0", ms=max(0.8, 150 / n), mew=0)
ax["pattern"].set(title=f"nonzeros of A ({n} x {n}, {nonzeros / n**2:.2%} filled)", xlabel="column",
                  ylabel="row", aspect="equal", xlim=(-5, n + 5), ylim=(n + 5, -5))
image = ax["solution"].imshow(results[SHOW][0], origin="lower", extent=(0, 1, 0, 1), vmin=0,
                              vmax=results["GMRES + ILU(0)"][0].max())
ax["solution"].set(title=f"solution u after {len(results[SHOW][1]) - 1} iterations\n({SHOW})", xlabel="x",
                   ylabel="y")
for key in ["pattern", "solution"]:
    ax[key].grid(False)
fig.colorbar(image, ax=ax["solution"], shrink=0.8)

print(f"unknowns n = {n}, nonzeros {nonzeros}, density {nonzeros / n**2:.2%}")
print(f"memory: {8 * n**2 / 1e6:.2f} MB as a full table, "
      f"{(12 * nonzeros + 4 * n + 4) / 1e6:.3f} MB in CSR format")
for name, (_, history) in results.items():
    below = np.flatnonzero(np.array(history) < TOLERANCE)
    needed = str(below[0]) if len(below) else f"> {MAX_ITER}"
    print(f"{name:<15} iterations to {TOLERANCE:g}: {needed:<6} last residual {history[-1]:.1e}")
plt.show()
