"""Forecast combinations: the combined MSE curve, the Bates-Granger weight and the combination puzzle.

Two forecasts with error SDs sigma_A, sigma_B and error correlation rho are averaged with weight w. The script
draws the exact MSE as a function of w and backtests weights estimated from short error histories.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SIGMA_A = 1.0     # error SD of forecast A, 0.5 .. 3
SIGMA_B = 1.2     # error SD of forecast B, 0.5 .. 3
RHO = 0.4         # error correlation, -0.9 .. 0.95
W = 0.5           # your weight on A, -0.25 .. 1.25
HISTORY = 20      # periods of past errors used to estimate the weight, 5 .. 100
REPS = 2000       # simulated histories per length
SEED = 11


def mse(w):
    """Exact MSE of w * e_A + (1 - w) * e_B for errors with the chosen SDs and correlation."""
    return (w ** 2 * SIGMA_A ** 2 + (1 - w) ** 2 * SIGMA_B ** 2
            + 2 * w * (1 - w) * RHO * SIGMA_A * SIGMA_B)


def bates_granger(var_a, var_b, cov):
    return (var_b - cov) / (var_a + var_b - 2 * cov)


w_star = bates_granger(SIGMA_A ** 2, SIGMA_B ** 2, RHO * SIGMA_A * SIGMA_B)
cov = np.array([[SIGMA_A ** 2, RHO * SIGMA_A * SIGMA_B], [RHO * SIGMA_A * SIGMA_B, SIGMA_B ** 2]])
rng = np.random.default_rng(SEED)


def backtest(n):
    """Estimate the weight from n past error pairs, REPS times; return the average exact MSE it achieves."""
    e = rng.multivariate_normal([0, 0], cov, size=(REPS, n))      # REPS histories of n error pairs
    var_a, var_b = (e[..., 0] ** 2).mean(1), (e[..., 1] ** 2).mean(1)
    cov_ab = (e[..., 0] * e[..., 1]).mean(1)
    w_hat = bates_granger(var_a, var_b, cov_ab)
    pick = np.where(var_a < var_b, SIGMA_A ** 2, SIGMA_B ** 2)      # use whichever did better in the past
    return mse(w_hat).mean(), pick.mean(), w_hat


lengths = np.array([5, 8, 10, 15, 20, 30, 40, 60, 80, 100])
results = [backtest(n) for n in lengths]
est, pick = np.array([r[0] for r in results]), np.array([r[1] for r in results])
w_hat_now = backtest(HISTORY)[2]

# --- draw ---------------------------------------------------------------
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
ws = np.linspace(min(-0.25, w_star - 0.15), max(1.25, w_star + 0.15), 300)
ax1.plot(ws, mse(ws), color="C0", lw=2.2, label="MSE(w), exact")
for w, c, lab in [(0, "C1", "B alone"), (1, "C2", "A alone"), (0.5, "0.4", "equal"), (w_star, "C7", "optimal w*")]:
    ax1.plot(w, mse(w), "o", color=c, label=f"{lab}: {mse(w):.3f}")
ax1.plot(W, mse(W), "o", mfc="none", mec="k", ms=11, label=f"your w = {W}")
ax1.set(xlabel="weight w on forecast A", ylabel="MSE of the combination", ylim=(0, None),
        title="combined MSE is a parabola in w")
ax1.legend(loc="upper center", fontsize=7.5)

ax2.hist(np.clip(w_hat_now, -1, 2), bins=40, range=(-1, 2), color="C6", alpha=0.75)
ax2.axvline(w_star, color="C7", ls="--", label=f"w* = {w_star:.2f}")
ax2.axvline(0.5, color="0.4", label="equal weights")
ax2.set(xlabel="estimated weight", ylabel="histories", title=f"weights estimated from {HISTORY} periods")
ax2.legend()

m_opt = mse(w_star)
ax3.axhline(mse(0.5) / m_opt, color="0.4", lw=2, label="equal weights")
ax3.plot(lengths, est / m_opt, "o-", color="C6", label="estimated Bates-Granger weights")
ax3.plot(lengths, pick / m_opt, "o-", color="C3", label="pick the better forecast")
ax3.axhline(1, color="C7", ls="--", label="true optimal weights")
ax3.set(xlabel="length of the error history (periods)", ylabel="MSE / optimal MSE", title="backtest")
ax3.legend()

print(f"MSE: A alone {SIGMA_A ** 2:.3f}, B alone {SIGMA_B ** 2:.3f}, equal {mse(0.5):.3f}, "
      f"your w {mse(W):.3f}, optimal (w* = {w_star:.3f}) {m_opt:.3f}")
for n, e_, p_ in zip(lengths, est, pick):
    print(f"history {n:3d}: estimated weights {e_:.3f}   pick the better {p_:.3f}")
plt.show()
