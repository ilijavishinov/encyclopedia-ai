"""Time-series classification: ROCKET (random kernels + ridge), the best shapelet, and 1-NN baselines.

Two classes of length-64 series differ only by a hidden motif (one wide bump vs. two narrow peaks) at a
random position. ROCKET turns each series into the max and PPV of random dilated kernels and fits ridge
regression; compared with 1-NN (Euclidean, DTW) and a single shapelet with a threshold.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
NOISE = 0.5        # SD of the white noise
POSITION = "any"   # "any" (random motif position) or "fixed" (always at step 26)
SEED = 1
TL, NTR, NTE, ML, KMAX, WIN = 64, 60, 80, 12, 500, 16
KLIST = [1, 2, 5, 10, 20, 50, 100, 200, 500]
rng = np.random.default_rng(SEED)

j = np.arange(ML)
MOTIF = {0: 2.2 * (1 - np.abs(j - 5.5) / 6),                                   # class A: one wide bump
         1: 2.2 * (np.clip(1 - np.abs(j - 2) / 2.2, 0, None) + np.clip(1 - np.abs(j - 9) / 2.2, 0, None))}


def make(n):
    X, y, at = np.zeros((n, TL)), np.arange(n) % 2, np.zeros(n, int)
    for i in range(n):
        ar = 0.0
        for t in range(TL):                                # drifting AR(1) background plus white noise
            ar = 0.9 * ar + 0.3 * rng.standard_normal()
            X[i, t] = 0.5 * ar + NOISE * rng.standard_normal()
        at[i] = 26 if POSITION == "fixed" else rng.integers(TL - ML + 1)
        X[i, at[i]:at[i] + ML] += MOTIF[y[i]]
    return X, y, at


def kernels(n):
    out = []
    for _ in range(n):
        ln = rng.choice([7, 9, 11])
        w = rng.standard_normal(ln)
        dil = int(2 ** rng.uniform(0, np.log2((TL - 1) / (ln - 1))))
        pad = (ln - 1) * dil // 2 if rng.random() < 0.5 else 0
        out.append((w - w.mean(), rng.uniform(-1, 1), dil, pad))
    return out


def transform(X, ks):                                      # 2 features per kernel: PPV and max
    F = np.zeros((len(X), 2 * len(ks)))
    for k, (w, b, dil, pad) in enumerate(ks):
        Xp = np.pad(X, ((0, 0), (pad, pad)))
        n = Xp.shape[1] - (len(w) - 1) * dil
        z = b + sum(w[q] * Xp[:, q * dil:q * dil + n] for q in range(len(w)))   # dilated convolution
        F[:, 2 * k], F[:, 2 * k + 1] = (z > 0).mean(axis=1), z.max(axis=1)
    return F


def ridge_acc(Ftr, ytr, Fte, yte):                         # dual ridge, penalty by leave-one-out
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-12
    A, B, t = (Ftr - mu) / sd, (Fte - mu) / sd, np.where(ytr == 1, 1.0, -1.0)
    G, best = A @ A.T, None
    for lam in np.array([0.01, 0.1, 1, 10, 100, 1000]) * max(1, A.shape[1] / 20):
        H = G @ np.linalg.inv(G + lam * np.eye(len(G)))   # hat matrix
        loo = np.sum(((t - H @ t) / (1 - np.diag(H))) ** 2)
        if best is None or loo < best[0]:
            best = (loo, lam)
    alpha = np.linalg.solve(G + best[1] * np.eye(len(G)), t)
    return np.mean(((B @ A.T @ alpha) > 0) == (yte == 1))


def dtw_all(a, B):                                        # DTW (band of +-WIN) from series a to every row of B
    D = np.full((len(B), TL + 1, TL + 1), np.inf)
    D[:, 0, 0] = 0
    for i in range(1, TL + 1):
        for k in range(max(1, i - WIN), min(TL, i + WIN) + 1):
            D[:, i, k] = (a[i - 1] - B[:, k - 1]) ** 2 + np.minimum(np.minimum(D[:, i - 1, k], D[:, i, k - 1]),
                                                                    D[:, i - 1, k - 1])
    return D[:, TL, TL]


def sub_dist(X, c):                                        # best mean-centred match of c in every row of X
    W = np.lib.stride_tricks.sliding_window_view(X, len(c), axis=1)
    W = W - W.mean(axis=2, keepdims=True)
    return ((W - (c - c.mean())) ** 2).sum(axis=2).min(axis=1)


Xtr, ytr, _ = make(NTR)
Xte, yte, at_te = make(NTE)
ks = kernels(KMAX)
Ftr, Fte = transform(Xtr, ks), transform(Xte, ks)
curve = [ridge_acc(Ftr[:, :2 * k], ytr, Fte[:, :2 * k], yte) for k in KLIST]
eu = np.mean(ytr[((Xte[:, None, :] - Xtr[None]) ** 2).sum(2).argmin(1)] == yte)
dt = np.mean([ytr[np.argmin(dtw_all(a, Xtr))] == c for a, c in zip(Xte, yte)])
best = None                                                # single best shapelet with a threshold
for s in range(20):
    for i in range(0, TL - ML + 1, 4):
        c = Xtr[s, i:i + ML]
        d = sub_dist(Xtr, c)
        for thr in np.sort(d)[:-1] + np.diff(np.sort(d)) / 2:
            acc = max(np.mean((d < thr) == (ytr == 0)), np.mean((d < thr) == (ytr == 1)))
            if best is None or acc > best[0]:
                best = (acc, c, thr, int(np.mean((d < thr) == (ytr == 1)) > 0.5))
sh = np.mean(((sub_dist(Xte, best[1]) < best[2]) == (yte == 1)) == bool(best[3]))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
for r in range(6):
    ax1.plot(Xtr[r] * 0.5 + 2.5 * r, color=f"C{ytr[r]}", lw=1.3)
ax1.set(xlabel="time", yticks=[], title="Training series (blue: one bump, orange: two peaks)")
ax2.semilogx(KLIST, curve, "o-", color="C4", label="ROCKET (ridge on PPV + max)")
for v, col, name in [(dt, "C2", "1-NN DTW"), (eu, "C1", "1-NN Euclidean"), (sh, "C5", "best single shapelet")]:
    ax2.axhline(v, color=col, ls="--", label=name)
ax2.set(xlabel="random kernels", ylabel="test accuracy", ylim=(0.4, 1.02), title="Accuracy on 80 test series")
ax2.legend(fontsize=8, loc="lower right")

print("ROCKET accuracy by kernels:", ", ".join(f"{k}: {a:.0%}" for k, a in zip(KLIST, curve)))
print(f"1-NN DTW {dt:.0%}   1-NN Euclidean {eu:.0%}   best shapelet {sh:.0%}")
plt.show()
