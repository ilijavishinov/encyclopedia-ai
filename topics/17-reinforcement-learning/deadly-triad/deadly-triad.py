"""The deadly triad: off-policy semi-gradient TD with linear features diverges on Baird's star.

Expected (synchronous) updates over all states, so every run is exact. Switch off one ingredient of the
triad (function approximation, bootstrapping, off-policy state mix) or change the update (target network,
gradient TD, emphatic TD) and watch the weight norm, the value error and the projected Bellman error.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ENV = "baird"      # "baird" (7 states, 8 weights) or "pair" (two states with values w and 2w)
METHOD = "td"      # "td" (semi-gradient), "target" (TD + target network), "tdc" (gradient TD), "etd" (emphatic)
FA = True          # function approximation: shared features (False = one weight per state)
BOOT = True        # bootstrapping: target r + gamma v(s') (False = the true return, 0 here)
OFF = True         # off-policy: states updated as often as the behaviour policy visits them
ALPHA = 0.01       # step size
C = 100            # target-network delay in sweeps
GAMMA, SWEEPS = 0.99, 1000


def make_env(name, fa):
    """Features X (row per state), start weights, next state under the target policy, update mixes."""
    if name == "baird":
        if fa:
            X = np.zeros((7, 8))
            X[np.arange(6), np.arange(6)] = 2
            X[:6, 7] = 1
            X[6, 6], X[6, 7] = 1, 2
            w0 = np.array([1, 1, 1, 1, 1, 1, 10, 1.0])
        else:
            X, w0 = np.eye(7), np.array([3, 3, 3, 3, 3, 3, 12.0])
        return X, w0, np.full(7, 6), np.full(7, 1 / 7), np.eye(7)[6]
    X = np.array([[1.0], [2.0]]) if fa else np.eye(2)
    w0 = np.array([1.0]) if fa else np.array([1.0, 2.0])
    return X, w0, np.array([1, -1]), np.array([1, 0.1]) / 1.1, np.array([0.5, 0.5])


X, w, nxt, d_off, d_on = make_env(ENV, FA)
d = d_off if OFF else d_on
n, k = X.shape
P = np.zeros((n, n))                                   # transitions of the target policy (deterministic)
P[np.arange(n)[nxt >= 0], nxt[nxt >= 0]] = 1
f = np.linalg.solve(np.eye(n) - GAMMA * P.T, d)        # emphasis (followon), interest 1 in every state
XtDX = X.T @ (d[:, None] * X) + 1e-10 * np.eye(k)
beta = min(10 * ALPHA, 0.5)                            # TDC's second step size


def proj(delta):                                       # projection onto the features in the D-norm
    return X @ np.linalg.solve(XtDX, X.T @ (d * delta))


w_t, u = w.copy(), np.zeros(k)
hist = {"norm": [], "ve": [], "pbe": [], "w": []}
for t in range(SWEEPS + 1):
    v = X @ w
    if METHOD == "target" and BOOT and t % C == 0:
        w_t = w.copy()
    v_b = X @ w_t if METHOD == "target" else v
    delta = (GAMMA * P @ v_b if BOOT else 0) - v       # expected TD error in every state
    delta_now = (GAMMA * P @ v if BOOT else 0) - v
    hist["norm"].append(np.linalg.norm(w))
    hist["ve"].append(np.sqrt(d @ v**2))               # true values are all 0
    hist["pbe"].append(np.sqrt(d @ proj(delta_now) ** 2))
    hist["w"].append(w.copy())
    if t == SWEEPS:
        break
    wd = f if (METHOD == "etd" and BOOT) else d
    Edx = X.T @ (wd * delta)
    if METHOD == "tdc" and BOOT:
        xu = X @ u
        w = w + ALPHA * (Edx - GAMMA * (P @ X).T @ (d * xu))
        u = u + beta * (Edx - X.T @ (d * xu))
    else:
        w = w + ALPHA * Edx

A = X.T @ (d[:, None] * (X - GAMMA * P @ X))          # key matrix of semi-gradient TD
H = {key: np.array(val) for key, val in hist.items()}

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
for i in range(k):
    a1.plot(H["w"][:, i], color=f"C{min(i, 7)}" if k > 2 else f"C{i}", lw=1.6, label=f"w{i + 1}")
a1.set(xlabel="sweep", ylabel="weight", title=f"{ENV}: weights over {SWEEPS} sweeps ({METHOD})")
a1.legend(ncol=2, fontsize=8)
a2.semilogy(H["norm"], "C0", lw=2.2, label="weight norm ‖w‖")
a2.semilogy(np.maximum(H["ve"], 1e-16), "C1", lw=2, label="value error √VE")
a2.semilogy(np.maximum(H["pbe"], 1e-16), "C2", lw=1.6, label="projected Bellman error √PBE")
a2.set(xlabel="sweep", ylabel="size (log scale)", title="does it converge?")
a2.legend(fontsize=8)

print(f"‖w‖: {H['norm'][0]:.3f} -> {H['norm'][-1]:.4g};  √VE: {H['ve'][0]:.3f} -> {H['ve'][-1]:.3g};"
      f"  √PBE at the end: {H['pbe'][-1]:.3g}")
print("eigenvalues of the semi-gradient key matrix A:", np.round(np.sort(np.linalg.eigvals(A).real), 4))
if ENV == "baird" and METHOD == "etd":
    print("emphasis per state:", np.round(f, 3))
plt.show()
