"""Random matrix theory: the Marchenko-Pastur law, the spiked model (BBP threshold) and eigenvalue clipping.

Draws n = p / gamma Gaussian rows with covariance I + theta e1 e1', compares the eigenvalue histogram of the sample
covariance with the Marchenko-Pastur density, sweeps theta to compare the top eigenvector's overlap with theory,
and measures how much clipping the noise eigenvalues improves the estimate.
NumPy draws different random numbers from the page, so single values differ slightly; the theory curves are identical.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
P = 150          # variables
GAMMA = 0.5      # aspect ratio p / n, 0.2 .. 2
THETA = 1.5      # strength of the planted factor, 0 .. 5
SEED = 1
SWEEP = np.linspace(0.1, 4, 20)   # factor strengths for the overlap curve (one data set each)


def edges(g):
    return (1 - np.sqrt(g)) ** 2, (1 + np.sqrt(g)) ** 2


def mp_pdf(x, g):
    lo, hi = edges(g)
    inside = (x > lo) & (x < hi)
    out = np.zeros_like(x)
    out[inside] = np.sqrt((hi - x[inside]) * (x[inside] - lo)) / (2 * np.pi * g * x[inside])
    return out


def top_theory(th, g):
    th = np.maximum(th, 1e-12)   # avoid 0 / 0; below the threshold the edge is returned anyway
    return np.where(th > np.sqrt(g), (1 + th) * (1 + g / th), edges(g)[1])


def overlap_theory(th, g):
    th = np.maximum(th, 1e-12)
    return np.where(th > np.sqrt(g), (1 - g / th ** 2) / (1 + g / th), 0.0)


def simulate(g, th, rng):
    """Sample covariance of n rows with covariance I + th e1 e1', its spectrum and the clipped estimate."""
    n = max(2, round(P / g))
    x = rng.standard_normal((n, P))
    x[:, 0] *= np.sqrt(1 + th)
    s = x.T @ x / n
    lam, vec = np.linalg.eigh(s)
    lam, vec = lam[::-1], vec[:, ::-1]                   # largest first
    edge = edges(P / n)[1]
    k = int(np.sum(lam > edge))                          # eigenvalues beyond the noise edge are kept
    xi = np.r_[lam[:k], np.full(P - k, lam[k:].mean())]  # the rest are replaced by their average (trace kept)
    clipped = (vec * xi) @ vec.T
    truth = np.eye(P)
    truth[0, 0] += th
    return dict(n=n, lam=lam, overlap=vec[0, 0] ** 2, k=k,
                err_s=np.linalg.norm(s - truth), err_c=np.linalg.norm(clipped - truth))


rng = np.random.default_rng(SEED)
cur = simulate(GAMMA, THETA, rng)
g = P / cur["n"]
lo, hi = edges(g)
sweep = [simulate(GAMMA, t, rng)["overlap"] for t in SWEEP]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
lam = cur["lam"][cur["lam"] > 1e-8]
counts, bins = np.histogram(lam, bins=40, range=(0, max(hi * 1.15, lam[0] * 1.08)))
dens = counts / (P * np.diff(bins))   # per variable, so exact zeros (gamma > 1) are left out of the area
ax1.bar(bins[:-1], dens, width=np.diff(bins) * 0.92, align="edge", color="C0", alpha=0.55,
        label=f"sample eigenvalues (p = {P}, n = {cur['n']})")
xs = np.linspace(max(lo, 1e-3), hi, 400)
ax1.plot(xs, mp_pdf(xs, g), color="C1", lw=2.2, label="Marchenko–Pastur density")
ax1.axvline(hi, color="C1", ls="--", lw=1)
ax1.axvline(1 + THETA, color="C2", ls="--", lw=1.4, label="true factor eigenvalue 1 + θ")
ax1.axvline(top_theory(THETA, g), color="C3", ls=":", lw=1.4, label="predicted top eigenvalue")
ax1.plot(cur["lam"][0], 0.03, "o", color="C3", label="top sample eigenvalue")
ax1.set(xlabel="eigenvalue of S", ylabel="density", title=f"Spectrum at γ = {g:.2f}, θ = {THETA}")
ax1.legend(fontsize=8)

ts = np.linspace(0, 5, 400)
ax2.plot(ts, overlap_theory(ts, g), color="C1", lw=2.2, label="theory (p, n → ∞)")
ax2.plot(SWEEP, sweep, "o", color="C0", label="simulated, one data set per θ")
ax2.plot(THETA, cur["overlap"], "o", mfc="none", mec="C3", ms=11, mew=1.8, label="current θ")
ax2.axvline(np.sqrt(g), color="0.6", ls="--", lw=1)
ax2.set(xlabel="factor strength θ", ylabel="overlap ⟨v̂, v⟩²", ylim=(0, 1), title=f"BBP threshold √γ = {np.sqrt(g):.2f}")
ax2.legend(fontsize=8)

print(f"noise band [{lo:.2f}, {hi:.2f}], observed [{lam[-1]:.2f}, {cur['lam'][0]:.2f}]")
print(f"top eigenvalue {cur['lam'][0]:.2f} (predicted {float(top_theory(THETA, g)):.2f}, true {1 + THETA:.2f}); "
      f"overlap^2 {cur['overlap']:.2f} (predicted {float(overlap_theory(THETA, g)):.2f})")
print(f"Frobenius error: sample S {cur['err_s']:.2f}, clipped {cur['err_c']:.2f} ({cur['k']} eigenvalue(s) kept)")
plt.show()
