"""Hierarchical forecast reconciliation.

Takes forecasts for a total, two regions and four shops that do not add up,
makes them consistent, and computes the expected error of every method exactly.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "MinT"          # shown in the top panel: bottom-up, top-down, OLS, WLS, MinT, MinT estimated
TOTAL_ERROR = 6.0        # typical error of the base forecast of the total
REGION_ERROR = 5.0
SHOP_ERROR = 5.0
CORRELATION = 0.4        # correlation between the shop errors
PAST_ERRORS = 24         # sample size for estimating the error covariance
SEED = 5

NAMES = ["Total", "A", "B", "A1", "A2", "B1", "B2"]
S = np.array([[1, 1, 1, 1],          # every row says which shops belong to that line
              [1, 1, 0, 0],
              [0, 0, 1, 1],
              [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
truth = S @ [30, 20, 35, 15]
LAST_YEARS_SHARES = np.array([0.36, 0.15, 0.31, 0.18])

# covariance of the base forecast errors
W = np.diag([TOTAL_ERROR, REGION_ERROR, REGION_ERROR, *[SHOP_ERROR] * 4]) ** 2
W[3:, 3:] = SHOP_ERROR**2 * (CORRELATION + (1 - CORRELATION) * np.eye(4))
root = np.linalg.cholesky(W)
rng = np.random.default_rng(SEED)


def least_squares_weights(W):
    """G = (S' W⁻¹ S)⁻¹ S' W⁻¹: the shop values whose sums fit all seven forecasts best."""
    A = S.T @ np.linalg.inv(W)
    return np.linalg.solve(A @ S, A)


def estimated_covariance(n):
    errors = rng.normal(size=(n, 7)) @ root.T
    return errors.T @ errors / n


def weights(method):
    """G turns the seven base forecasts into four shop forecasts."""
    if method == "bottom-up":
        return np.eye(7)[3:]
    if method == "top-down":
        return np.outer(LAST_YEARS_SHARES, np.eye(7)[0])
    return least_squares_weights({"OLS": np.eye(7), "WLS": np.diag(np.diag(W)), "MinT": W,
                                  "MinT estimated": estimated_covariance(PAST_ERRORS)}[method])


def expected_squared_errors(G):
    """Exact: variance of the errors that pass through the weights, plus the squared bias."""
    M = S @ G
    return np.diag(M @ W @ M.T) + (M @ truth - truth) ** 2


def by_level(squared):
    return np.sqrt([squared[0], squared[1:3].mean(), squared[3:].mean(), squared.mean()])


# --- compute ------------------------------------------------------------
base = np.maximum(0, truth + root @ rng.normal(size=7))
final = S @ weights(METHOD) @ base

table = {"base": by_level(np.diag(W))}
for method in ["bottom-up", "top-down", "OLS", "WLS", "MinT"]:
    table[method] = by_level(expected_squared_errors(weights(method)))
samples = [expected_squared_errors(weights("MinT estimated")) for _ in range(60)]
table["MinT estimated"] = by_level(np.mean(samples, axis=0))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["bars", "bars"], ["error", "weights"]], figsize=(9, 7.5), layout="constrained")
x = np.arange(7)
ax["bars"].bar(x - 0.2, base, 0.38, label="base forecast")
ax["bars"].bar(x + 0.2, final, 0.38, label=f"after {METHOD}")
ax["bars"].hlines(truth, x - 0.45, x + 0.45, "k", ls="--", lw=1.5, label="truth")
for i in range(7):
    ax["bars"].text(i - 0.2, base[i] + 1, f"{base[i]:.1f}", ha="center", fontsize=8)
    ax["bars"].text(i + 0.2, final[i] + 1, f"{final[i]:.1f}", ha="center", fontsize=8)
ax["bars"].set_xticks(x, NAMES)
ax["bars"].set_title(f"base: A + B = {base[1] + base[2]:.1f}, total = {base[0]:.1f}    "
                     f"reconciled: A + B = {final[1] + final[2]:.1f}, total = {final[0]:.1f}")
ax["bars"].legend()

for k, (method, errors) in enumerate(table.items()):
    ax["error"].bar(np.arange(4) + (k - 3) * 0.115, errors, 0.105, label=method,
                    color=["0.4", "C6", "C4", "C3", "C2", "C0", "C1"][k])
ax["error"].set_xticks(range(4), ["total", "regions", "shops", "all 7"])
ax["error"].set(title="expected error by level", ylabel="RMSE")
ax["error"].legend(ncols=2)

M = S @ weights(METHOD)
ax["weights"].imshow(M, cmap="RdBu", vmin=-1.2, vmax=1.2)
for i in range(7):
    for j in range(7):
        ax["weights"].text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5)
ax["weights"].set_xticks(x, NAMES)
ax["weights"].set_yticks(x, NAMES)
ax["weights"].set(title="influence of a base forecast (column)\non a final forecast (row)")
ax["weights"].grid(False)

print(f"{'expected RMSE':<16}{'total':>8}{'regions':>9}{'shops':>8}{'all 7':>8}")
for method, errors in table.items():
    print(f"{method:<16}{errors[0]:8.2f}{errors[1]:9.2f}{errors[2]:8.2f}{errors[3]:8.2f}")
print(f"this example: error {np.sqrt(np.mean((base - truth) ** 2)):.2f} before, "
      f"{np.sqrt(np.mean((final - truth) ** 2)):.2f} after {METHOD}")
plt.show()
