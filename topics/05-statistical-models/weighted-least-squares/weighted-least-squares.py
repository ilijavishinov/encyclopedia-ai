"""Weighted & generalized least squares.

Rescales data whose noise is unequal or correlated until the noise is plain again,
and computes exactly how much precision each degree of correction buys.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
KIND = "unequal"    # unequal (noise grows with x), correlated (x jumps around), trend (correlated, x = time)
STRENGTH = 0.8      # how unequal or how correlated, 0.1 to 1
CORRECTION = 1.0    # 0 = ordinary least squares, 1 = the true noise model
N = 40
SEED = 3
INTERCEPT, SLOPE = 4.0, 1.0

rho = 0.95 * STRENGTH                                # correlation of neighbouring errors


def sigma(x):
    return 0.45 * np.exp(2.5 * STRENGTH * x / 10)


def whitening(correction):
    """Matrix T that would make the noise plain if `correction` times the true pattern were right."""
    if KIND == "unequal":
        return np.diag(sigma(x)**-correction)        # divide each row by its noise level
    r = min(0.99, correction * rho)
    T = np.eye(N) - r * np.eye(N, k=-1)              # subtract r times the previous row
    T[0, 0] = np.sqrt(1 - r**2)                      # the first row has no predecessor
    return T


def analyse(correction):
    """Exact real standard error of the slope, and the one the method reports on average."""
    T = whitening(correction)
    Z, S = T @ X, T @ Sigma @ T.T                    # transformed predictors and noise covariance
    A = np.linalg.solve(Z.T @ Z, Z.T)                # coefficients = A @ (T @ y)
    real = np.sqrt((A @ S @ A.T)[1, 1])
    expected_s2 = np.trace(S - Z @ A @ S) / (N - 2)  # average residual variance
    return real, np.sqrt(expected_s2 * np.linalg.inv(Z.T @ Z)[1, 1]), S


def fit(correction):
    T = whitening(correction)
    return np.linalg.lstsq(T @ X, T @ y, rcond=None)[0]


def correction_from_residuals():
    """Feasible GLS: learn the noise pattern from the least-squares residuals (1 = exactly the truth)."""
    e = y - X @ fit(0)
    if KIND == "unequal":                            # slope of log e² against x
        return np.polyfit(x, np.log(e**2), 1)[0] / (0.5 * STRENGTH)
    return (e[1:] @ e[:-1]) / (e @ e) / rho


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
x = rng.uniform(0, 10, N) if KIND == "correlated" else 10 * (np.arange(N) + 0.5) / N
X = np.column_stack([np.ones(N), x])
lag = abs(np.subtract.outer(np.arange(N), np.arange(N)))
Sigma = np.diag(sigma(x)**2) if KIND == "unequal" else 4 * rho**lag
y = X @ [INTERCEPT, SLOPE] + np.linalg.cholesky(Sigma) @ rng.normal(size=N)

ols, corrected = fit(0), fit(CORRECTION)
amounts = np.linspace(0, 1.5, 61)
real, reported = np.array([analyse(c)[:2] for c in amounts]).T
real_now, reported_now, whitened = analyse(CORRECTION)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["data", "data"], ["se", "noise"]], figsize=(9, 7.5),
                             height_ratios=[1.2, 1], layout="constrained")
if KIND == "unequal":
    weight = sigma(x)**(-2 * CORRECTION)
    area = 8 + 90 * weight / weight.max()
else:
    area = 30
    ax["data"].plot(x, y, color="0.7", lw=0.7)       # joined in time order
ax["data"].scatter(x, y, s=area, alpha=0.8,
                   label="data (area = weight)" if KIND == "unequal" else "data, in time order")
g = np.array([0, 10])
ax["data"].plot(g, INTERCEPT + SLOPE * g, "--", color="C2", label="true line")
ax["data"].plot(g, ols[0] + ols[1] * g, color="C3", label=f"ordinary least squares, slope {ols[1]:.2f}")
ax["data"].plot(g, corrected[0] + corrected[1] * g, color="C6", lw=2.5,
                label=f"corrected fit, slope {corrected[1]:.2f}")
ax["data"].set(title=f"noise: {KIND}", xlabel="x", ylabel="y")
ax["data"].legend()

ax["se"].plot(amounts, real, color="C0", lw=2.5, label="real")
ax["se"].plot(amounts, reported, "--", color="C3", label="reported by the method")
ax["se"].plot(CORRECTION, real_now, "o", color="C0")
ax["se"].axvline(1, color="C2", ls=":", label="true noise model")
ax["se"].set(title="standard error of the slope", xlabel="correction applied", ylim=(0, None))
ax["se"].legend()

top = np.diag(whitened).max()
ax["noise"].imshow(whitened / top, cmap="RdBu_r", vmin=-1, vmax=1)
ax["noise"].set(title="noise covariance after correction", xticks=[], yticks=[])
ax["noise"].grid(False)

print("                     real SE   reported SE")
print(f"ordinary (0)         {real[0]:.3f}     {reported[0]:.3f}")
print(f"correction {CORRECTION:<8}  {real_now:.3f}     {reported_now:.3f}")
print(f"variance of ordinary / corrected: {(real[0] / real_now)**2:.2f}")
print(f"correction estimated from the residuals: {correction_from_residuals():.2f}")
plt.show()
