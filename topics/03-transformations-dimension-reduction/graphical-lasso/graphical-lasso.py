"""Graphical lasso: recover a hidden sparse network of direct dependencies from Gaussian samples.

A true precision matrix (a ring of strong links plus weaker random chords) is hidden among P variables; N samples are
drawn and the graphical lasso is solved by block coordinate descent along a path of penalties. The script reports edge
precision and recall, compares with thresholding plain correlations, and lets EBIC choose the penalty.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
P = 20             # variables (10 ... 30)
N = 200            # samples (20 ... 1000)
LAM = "ebic"       # a penalty such as 0.36, or "ebic" to let the extended BIC choose
SEED = 1           # numpy draws differ from the page's, so the network and the exact numbers differ

LAMS = 0.6 * (0.01 / 0.6) ** (np.arange(25) / 24)      # the path, strong to weak penalty
rng = np.random.default_rng(SEED)


def truth(p):
    """Precision matrix: ring links of -0.45, 0.4p random chords of +-(0.15...0.25), scaled to unit variances."""
    T, edges = np.eye(p), set()
    for i in range(p):
        j = (i + 1) % p
        T[i, j] = T[j, i] = -0.45
        edges.add((min(i, j), max(i, j)))
    for _ in range(round(0.4 * p)):
        a, b = rng.integers(p, size=2)
        if a != b and (min(a, b), max(a, b)) not in edges:
            T[a, b] = T[b, a] = rng.choice([-1, 1]) * (0.15 + 0.1 * rng.random())
            edges.add((min(a, b), max(a, b)))
    lmin = np.linalg.eigvalsh(T).min()
    if lmin < 0.1:
        T += (0.1 - lmin) * np.eye(p)                       # keep it positive definite
    S = np.linalg.inv(T)
    d = np.sqrt(np.diag(S))
    return T * np.outer(d, d), S / np.outer(d, d), edges


def soft(x, t):
    return np.sign(x) * np.maximum(np.abs(x) - t, 0)


def glasso(S, lam, W=None, B=None, sweeps=60, free=None):
    """Block coordinate descent (Friedman, Hastie & Tibshirani 2008) with an unpenalised diagonal.
    W estimates Sigma, B[j] holds the lasso coefficients of column j (warm starts). free: optional mask of allowed edges."""
    p = len(S)
    W = S.copy() if W is None else W
    B = np.zeros((p, p - 1)) if B is None else B
    np.fill_diagonal(W, np.diag(S))
    for _ in range(sweeps):
        change = 0.0
        for j in range(p):
            idx = np.r_[0:j, j + 1:p]
            W11, s12, beta = W[np.ix_(idx, idx)], S[idx, j], B[j]
            for _ in range(200):                           # lasso: min 1/2 b'W11 b - s12'b + lam |b|_1
                dmax = 0.0
                for a in range(p - 1):
                    if free is not None and not free[idx[a], j]:
                        beta[a] = 0.0
                        continue
                    r = s12[a] - W11[a] @ beta + W11[a, a] * beta[a]
                    nb = soft(r, lam) / W11[a, a]
                    dmax = max(dmax, abs(nb - beta[a]))
                    beta[a] = nb
                if dmax < 1e-6:
                    break
            w12 = W11 @ beta
            change += np.abs(w12 - W[idx, j]).sum()
            W[idx, j] = W[j, idx] = w12
        if change / p**2 < 1e-6:
            break
    Th = np.zeros((p, p))
    for j in range(p):                                     # theta_22 = 1/(w_22 - w12'b), theta_12 = -b theta_22
        idx = np.r_[0:j, j + 1:p]
        t22 = 1 / (W[j, j] - W[idx, j] @ B[j])
        Th[j, j], Th[idx, j] = t22, -B[j] * t22
    return (Th + Th.T) / 2, W, B


def edges_of(Th):
    return {(i, j) for i in range(len(Th)) for j in range(i + 1, len(Th)) if abs(Th[i, j]) > 1e-8}


def pcor(Th):
    d = np.sqrt(np.diag(Th))
    R = -Th / np.outer(d, d)
    np.fill_diagonal(R, 1)
    return R


Theta, Sigma, true_edges = truth(P)
X = rng.multivariate_normal(np.zeros(P), Sigma, size=N)
S = np.corrcoef(X, rowvar=False)
pairs = sorted(((abs(S[i, j]), (i, j)) for i in range(P) for j in range(i + 1, P)), reverse=True)

path, W, B = [], None, None
for lam in LAMS:                                           # warm starts along the path
    Th, W, B = glasso(S, lam, W, B)
    E = edges_of(Th)
    tp = len(E & true_edges)
    free = np.abs(Th) > 1e-8                               # EBIC on the unpenalised refit of the selected graph
    Tr = glasso(S, 0.0, free=free)[0]
    ll = N / 2 * (np.linalg.slogdet(Tr)[1] - np.trace(S @ Tr))
    ebic = -2 * ll + len(E) * np.log(N) + 4 * 0.5 * len(E) * np.log(P)
    thr = {e for _, e in pairs[:len(E)]}                   # rival: the same number of largest |correlations|
    path.append(dict(lam=lam, Th=Th, E=E, prec=tp / max(len(E), 1), rec=tp / len(true_edges),
                     thr=len(thr & true_edges) / max(len(E), 1), ebic=ebic))

best = int(np.argmin([q["ebic"] for q in path]))
k = best if LAM == "ebic" else int(np.argmin(np.abs(LAMS - LAM)))
q = path[k]
print(f"{P} variables, {N} samples, {len(true_edges)} true edges among {P * (P - 1) // 2} pairs")
print(f"pairs with |r| > 0.1: {sum(v > 0.1 for v, _ in pairs)},  > 0.2: {sum(v > 0.2 for v, _ in pairs)}")
print(f"EBIC picks lambda = {LAMS[best]:.3f} ({len(path[best]['E'])} edges)")
print(f"lambda = {q['lam']:.3f}: {len(q['E'])} edges, precision {q['prec']:.0%}, recall {q['rec']:.0%}; "
      f"thresholded correlations, same count: precision {q['thr']:.0%}")

fig, axs = plt.subplots(1, 5, figsize=(21, 4.4), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1.5]))
ang = np.pi / 2 + 2 * np.pi * np.arange(P) / P
pos = np.c_[np.cos(ang), np.sin(ang)]
ax = axs[0]
for i, j in true_edges - q["E"]:
    ax.plot(*pos[[i, j]].T, "--", color="grey", lw=1)
for i, j in q["E"]:
    ax.plot(*pos[[i, j]].T, color="tab:green" if (i, j) in true_edges else "tab:red", lw=2 if (i, j) in true_edges else 1.3)
ax.scatter(*pos.T, s=220, c="white", edgecolors="k", zorder=3)
for i, (x, y) in enumerate(pos):
    ax.text(x, y, str(i + 1), ha="center", va="center", fontsize=8, zorder=4)
ax.set(aspect="equal", title=f"graph at lambda = {q['lam']:.3f}\n(green true, red false, dashed missed)")
ax.axis("off")
for ax, M, t in [(axs[1], S, "data correlation"), (axs[2], pcor(q["Th"]), "estimated partial corr."),
                 (axs[3], pcor(Theta), "true partial corr.")]:
    M = M - np.diag(np.diag(M))
    ax.imshow(M, cmap="RdBu", vmin=-0.6, vmax=0.6)
    ax.set(title=t, xticks=[], yticks=[])
ax = axs[4]
ax.semilogx(LAMS, [r["prec"] for r in path], label="edge precision")
ax.semilogx(LAMS, [r["rec"] for r in path], label="edge recall")
ax.semilogx(LAMS, [r["thr"] for r in path], "--", color="grey", label="thresholded correlations")
ax.axvline(LAMS[best], color="k", lw=1, label="EBIC choice")
ax.invert_xaxis()
ax.set(xlabel="penalty lambda (strong -> weak)", title="along the path")
ax.legend(fontsize=8)
plt.show()
