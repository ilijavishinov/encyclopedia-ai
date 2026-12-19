"""Factor analysis: a few hidden causes behind many correlated scores.

Simulates eight school tests driven by two abilities, fits factor analysis
with EM, rotates it with varimax and compares the loadings with PCA.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ESSAY_NOISE = 3.0   # how much noisier the essay marks are than the other tests
N = 400             # number of pupils
VARIMAX = True      # rotate to simple structure
TURN = 0.0          # extra rotation of the factor axes in degrees
SEED = 1

TESTS = ["vocabulary", "reading", "grammar", "essay", "arithmetic", "algebra", "geometry", "physics"]
TRUE_LOADINGS = np.array([[0.85, 0.05], [0.8, 0.1], [0.7, 0.1], [0.65, 0.05],
                          [0.1, 0.8], [0.05, 0.85], [0.1, 0.7], [0.35, 0.6]])   # columns: language, maths
P = len(TESTS)


def fit_factor_analysis(S, k, n, iterations=2000):
    """EM for S = L L' + diag(psi). Returns loadings L, private variances psi, log-likelihood and BIC."""
    lam, V = np.linalg.eigh(S)
    L = V[:, ::-1][:, :k] * np.sqrt(0.6 * lam[::-1][:k])     # start near PCA
    psi = 0.5 * np.diag(S) if k else np.diag(S).copy()
    for _ in range(iterations if k else 0):
        G = np.linalg.inv(np.eye(k) + (L.T / psi) @ L)       # uncertainty of the factors given the scores
        B = G @ (L.T / psi)                                  # E[factors | scores] = B @ scores
        new_L = S @ B.T @ np.linalg.inv(G + B @ S @ B.T)     # regress scores on the expected factors
        psi = np.maximum(np.diag(S) - (new_L * (S @ B.T)).sum(1), 0.005)
        converged = abs(new_L - L).max() < 1e-7
        L = new_L
        if converged:
            break
    Sigma = L @ L.T + np.diag(psi)
    loglik = -n / 2 * (P * np.log(2 * np.pi) + np.linalg.slogdet(Sigma)[1] + np.trace(np.linalg.solve(Sigma, S)))
    free_parameters = P * k + P - k * (k - 1) / 2            # rotations do not count
    return L, psi, loglik, free_parameters * np.log(n) - 2 * loglik


def rotate(L, angle):
    c, s = np.cos(angle), np.sin(angle)
    return L @ np.array([[c, -s], [s, c]])


def varimax_criterion(L):
    return (L**2).var(axis=0).sum()


def tidy(L):
    """Rotate, then match order and sign of the factors to (language, maths) so that tables are comparable."""
    if VARIMAX:
        grid = np.radians(np.arange(0, 90, 0.01))
        L = rotate(L, max(grid, key=lambda a: varimax_criterion(rotate(L, a))))
    match = abs(L.T @ TRUE_LOADINGS)
    if np.trace(match) < np.trace(match[::-1]):
        L = L[:, ::-1]
    L = L * np.where((L * TRUE_LOADINGS).sum(0) < 0, -1, 1)
    return rotate(L, np.radians(TURN))


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
private = 1 - (TRUE_LOADINGS**2).sum(1)                      # every test has total variance 1 ...
private[TESTS.index("essay")] *= ESSAY_NOISE**2              # ... except the noisy essay
X = rng.normal(size=(N, 2)) @ TRUE_LOADINGS.T + rng.normal(size=(N, P)) * np.sqrt(private)
S = np.cov(X.T, bias=True)

fits = [fit_factor_analysis(S, k, N) for k in range(5)]
raw, psi, loglik, _ = fits[2]
bic = np.array([f[3] for f in fits])
lam, V = np.linalg.eigh(S)
tables = {"truth": TRUE_LOADINGS, "factor analysis": tidy(raw), "PCA": tidy(V[:, :-3:-1] * np.sqrt(lam[:-3:-1]))}

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9.5, 7.6), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1.35, 1])
plane, bars = top.subplots(1, 2, width_ratios=[1.5, 1])
for j, (x, y) in enumerate(tables["factor analysis"]):
    color = "C1" if j < 4 else "C0"
    plane.annotate("", (x, y), (0, 0), arrowprops=dict(arrowstyle="->", color=color, lw=2))
    plane.annotate(TESTS[j], (x, y), xytext=(5, -3 - 9 * (j % 4 == 0)), textcoords="offset points", color=color, size=8.5)
plane.plot(*TRUE_LOADINGS.T, "o", mfc="none", mec="k", ms=6, label="true loadings")
plane.add_patch(plt.Circle((0, 0), 1, fill=False, ls="--", color="0.6"))
plane.set(title="factor loadings (blue: maths, orange: language)", xlabel="factor 1", ylabel="factor 2",
          xlim=(-0.35, 1.25), ylim=(min(-0.25, tables["factor analysis"].min() - 0.1), 1.1))
plane.legend(loc="upper right")
bars.bar(range(5), bic - bic.min(), color=["C2" if b == bic.min() else "0.7" for b in bic])
bars.set(title=f"BIC minus best (best: {bic.argmin()} factors)", xlabel="number of factors")
for a, (name, L) in zip(bottom.subplots(1, 3), tables.items()):
    a.imshow(L, cmap="RdBu_r", vmin=-1.8, vmax=1.8, aspect="auto")
    for i, j in np.ndindex(*L.shape):
        a.text(j, i, f"{L[i, j]:.2f}", ha="center", va="center", size=9)
    a.set(title=name, xticks=[0, 1], xticklabels=["factor 1", "factor 2"])
    a.set_yticks(range(P), TESTS if name == "truth" else [""] * P)
    a.grid(False)

essay = TESTS.index("essay")
print(f"log-likelihood, 2 factors   {loglik:.1f}")
print(f"varimax criterion           {varimax_criterion(tables['factor analysis']):.3f}")
print(f"essay variance              shared {(raw[essay] ** 2).sum():.2f}, private {psi[essay]:.2f}")
for name in ["factor analysis", "PCA"]:
    print(f"loading error, {name:<16} {np.sqrt(((tables[name] - TRUE_LOADINGS) ** 2).mean()):.3f}")
print("BIC minus best, 0-4 factors", np.round(bic - bic.min()).astype(int))
plt.show()
