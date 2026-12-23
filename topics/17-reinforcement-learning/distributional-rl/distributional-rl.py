"""Distributional RL: learn the whole return distribution of a risky and a safe path, then choose by the mean or by CVaR.

From the start, the risky path takes 3 steps and the safe path 6; each step gives -1 (plus noise SIGMA). On each risky step
the walker slips with probability Q: the reward is -10 and the episode ends. A tabular learner keeps one distribution per
state, categorical (C51) or quantiles (QR), and updates it by distributional temporal-difference learning (gamma = 1).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
REP = "c51"        # "c51" (fixed atoms, learned probabilities) or "qr" (fixed probabilities, learned quantiles)
N = 21             # atoms or quantiles (5, 11, 21, 41, 81)
SIGMA = 0.0        # reward noise per step
Q = 0.05           # slip probability per risky step
ALPHA = 0.2        # risk level for CVaR (1 = mean)
EPISODES = 10000
SEED = 1           # numpy draws differ from the page's, so the learned numbers differ a little

VMIN, VMAX, PATH = -18.0, 2.0, [3, 6]
rng = np.random.default_rng(SEED)
z = np.linspace(VMIN, VMAX, N)
dz = z[1] - z[0]
tau = (2 * np.arange(N) + 1) / (2 * N)
D = [[np.full(N, 1 / N) if REP == "c51" else np.zeros(N) for _ in range(k)] for k in PATH]
visits = [[0] * k for k in PATH]


def project(atoms, probs):
    """C51 projection: split each atom's probability between the two nearest grid points."""
    b = (np.clip(atoms, VMIN, VMAX) - VMIN) / dz
    lo = np.minimum(np.floor(b + 1e-9).astype(int), N - 1)
    hi = np.minimum(lo + 1, N - 1)
    w = b - lo
    out = np.zeros(N)
    np.add.at(out, lo, probs * (1 - w))
    np.add.at(out, hi, probs * w)
    return out


def update(a, k, r, terminal):
    visits[a][k] += 1
    n = visits[a][k]
    if REP == "c51":   # move towards the projected target r + Z(next)
        target = project(np.array([r]), np.array([1.0])) if terminal else project(r + z, D[a][k + 1])
        eta = n ** -0.85
        D[a][k] = (1 - eta) * D[a][k] + eta * target
    else:              # quantile regression: up by tau_i, down by 1 - tau_i, averaged over the target samples
        y = np.array([r]) if terminal else r + D[a][k + 1]
        eta = max(0.03, 5 / np.sqrt(n))
        D[a][k] = D[a][k] + eta * (tau - (y[None, :] < D[a][k][:, None]).mean(1))


def dist(a, d=None):
    d = D[a][0] if d is None else d
    return (z, d) if REP == "c51" else (d, np.full(N, 1 / N))


def cvar(v, p, alpha):
    """Average of the worst alpha share of a discrete distribution."""
    o = np.argsort(v)
    v, p = v[o], p[o]
    take = np.clip(np.minimum(np.cumsum(p), alpha) - (np.cumsum(p) - p), 0, None)
    return (take * v).sum() / alpha


history = []
for ep in range(EPISODES):
    a = ep % 2                                         # explore: try the two paths in turn
    for k in range(PATH[a]):
        slip = a == 0 and rng.random() < Q
        r = -10.0 if slip else -1 + SIGMA * rng.standard_normal()
        terminal = slip or k == PATH[a] - 1
        update(a, k, r, terminal)
        if terminal:
            break
    if (ep + 1) % 100 == 0:
        history.append([cvar(*dist(b), ALPHA) for b in (0, 1)])

# true return distributions by simulation
M = 100_000
ret, alive = np.zeros(M), np.ones(M, bool)
for k in range(3):
    s = alive & (rng.random(M) < Q)
    ret[s] -= 10
    ok = alive & ~s
    ret[ok] += -1 + SIGMA * rng.standard_normal(ok.sum())
    alive = ok
true = [np.sort(ret), np.sort(-6 + SIGMA * np.sqrt(6) * rng.standard_normal(M))]
tcvar = lambda s, al: s[:max(1, round(al * len(s)))].mean()

names = ["risky", "safe"]
for a in (0, 1):
    v, p = dist(a)
    print(f"{names[a]:5s}: learned mean {v @ p:6.2f}, CVaR {cvar(v, p, ALPHA):6.2f} | "
          f"true mean {true[a].mean():6.2f}, CVaR {tcvar(true[a], ALPHA):6.2f}")
alphas = np.round(np.arange(0.01, 1.001, 0.01), 2)
wins_l = [al for al in alphas if cvar(*dist(0), al) > cvar(*dist(1), al)]
wins_t = [al for al in alphas if tcvar(true[0], al) > tcvar(true[1], al)]
print(f"risky path chosen for alpha >= {min(wins_l) if wins_l else 'never'} (learned), "
      f"{min(wins_t) if wins_t else 'never'} (true)")

fig, axs = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
bins = np.arange(VMIN - 0.5, VMAX + 1, 1)
for a, ax in zip((0, 1), axs):
    v, p = dist(a)
    ax.hist(true[a], bins=bins, weights=np.full(M, 1 / M), color="grey", alpha=0.35, label="true")
    lb = np.histogram(v, bins=bins, weights=p)[0]
    ax.bar(bins[:-1] + 0.5, lb, width=0.45, color=["tab:orange", "tab:green"][a], label="learned")
    ax.axvline(v @ p, color="k", lw=1, label="mean")
    ax.axvline(cvar(v, p, ALPHA), color="tab:red", ls="--", label=f"CVaR alpha={ALPHA}")
    ax.set(title=f"{names[a]} path ({REP}, N={N}), sqrt height scale", xlabel="return")
    ax.set_yscale("function", functions=(np.sqrt, np.square))
    ax.legend(fontsize=8)
h = np.array(history)
eps = np.arange(1, len(h) + 1) * 100
for a, c in zip((0, 1), ["tab:orange", "tab:green"]):
    axs[2].plot(eps, h[:, a], color=c, label=f"{names[a]}, learned")
    axs[2].axhline(tcvar(true[a], ALPHA), color=c, ls="--", lw=1)
axs[2].set(xlabel="episodes", ylabel=f"CVaR at alpha={ALPHA}", title="during training (dashed: true)")
axs[2].legend(fontsize=8)
plt.show()
