"""Comparing two forecasters: paired t-test vs Diebold-Mariano.

Simulates the errors of two models on the same test cases, tests whether their squared errors
differ, and measures how often each test is wrong when forecasts look h steps ahead.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --- knobs (same as on the page) ---------------------------------------
GAP = 0.0          # true difference: MSE of B = (1 + GAP) x MSE of A
HORIZON = 6        # forecast horizon h (top plot, readouts), 1 to 12
CORRELATION = 0.7  # between the two models' errors, 0 to 0.95
T = 150            # number of test cases
N_SIMS = 200       # simulated test sets per horizon (bottom plot)
SEED = 1

HORIZONS = np.arange(1, 13)


def simulate_errors(h, n_sets, rng):
    """h-step errors are sums of h shocks, so neighbours share h - 1 of them. Shape (n_sets, T)."""
    def overlapping_sums():
        total = np.cumsum(rng.normal(size=(n_sets, T + h)), axis=1)
        total = np.pad(total, ((0, 0), (1, 0)))
        return (total[:, h:h + T] - total[:, :T]) / np.sqrt(h)

    shared, own_a, own_b = overlapping_sums(), overlapping_sums(), overlapping_sums()
    own = np.sqrt(1 - CORRELATION**2)
    return CORRELATION * shared + own * own_a, np.sqrt(1 + GAP) * (CORRELATION * shared + own * own_b)


def autocovariance(d, k):
    c = d - d.mean(axis=1, keepdims=True)
    return (c[:, k:] * c[:, :T - k]).sum(axis=1) / T


def compare(error_a, error_b, h):
    """p-values of the three tests, plus the ingredients. Works on many test sets at once."""
    loss_a, loss_b = error_a**2, error_b**2
    d = loss_b - loss_a                                # loss differential, case by case
    mean, g0 = d.mean(axis=1), autocovariance(d, 0)

    # naive paired t-test: pretends that the d_t are independent
    t_naive = mean / np.sqrt(g0 / (T - 1))

    # Diebold-Mariano: long-run variance with Newey-West weights, then the small-sample correction
    q = max(1, h)
    long_run = g0 + 2 * sum((1 - k / (q + 1)) * autocovariance(d, k) for k in range(1, q + 1))
    t_dm = mean / np.sqrt(long_run / T) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)

    # unpaired: treats the two MSEs as if they came from different test sets
    t_unpaired = mean / np.sqrt((loss_a.var(axis=1, ddof=1) + loss_b.var(axis=1, ddof=1)) / T)

    p = {"naive paired t-test": 2 * stats.t.sf(abs(t_naive), T - 1),
         "Diebold-Mariano": 2 * stats.t.sf(abs(t_dm), T - 1),
         "unpaired": 2 * stats.t.sf(abs(t_unpaired), 2 * T - 2)}
    return {"p": p, "d": d, "mean": mean, "se naive": np.sqrt(g0 / T), "se HAC": np.sqrt(long_run / T),
            "lag-1 autocorrelation": autocovariance(d, 1) / g0}


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
errors = simulate_errors(HORIZON, 1, rng)              # one test set, shown in the top plot
one = compare(*errors, HORIZON)
rejected = {name: [] for name in one["p"]}             # share of test sets with p < 0.05
for h in HORIZONS:
    for name, p in compare(*simulate_errors(h, N_SIMS, rng), h)["p"].items():
        rejected[name].append(np.mean(p < 0.05))

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7.5), layout="constrained")
d, mean = one["d"][0], one["mean"][0]
limit = 1.1 * np.quantile(abs(d), 0.98)
top.plot(d, ".-", color="0.5", lw=0.6, ms=4, label="loss differential $d_t$")
for kind, color, alpha in [("HAC", "C0", 0.25), ("naive", "C3", 0.5)]:
    se = one[f"se {kind}"][0]
    top.axhspan(mean - 2 * se, mean + 2 * se, color=color, alpha=alpha, lw=0, label=f"mean ± 2 SE, {kind}")
top.axhline(mean, color="k", lw=2, label="mean")
top.axhline(0, color="k", lw=0.8, ls=":")
top.set(title=f"one test set, horizon h = {HORIZON}", xlabel="test case t (time order)",
        ylabel="loss of B − loss of A", ylim=(-limit, 1.35 * limit))
top.legend(loc="upper center", ncols=4)

for (name, rate), color in zip(rejected.items(), ["C3", "C0", "C6"]):
    bottom.plot(HORIZONS, rate, "o-", ms=4, lw=2, color=color, label=name)
bottom.axhline(0.05, color="0.4", ls="--", label="5% level")
bottom.axvline(HORIZON, color="0.5", ls=":")
bottom.set(title=("power" if GAP else "false alarms") + ": share of test sets with p < 0.05",
           xlabel="forecast horizon h",
           ylabel="rejection rate", xticks=HORIZONS, ylim=(0, 1.02))
bottom.legend(loc="upper left" if GAP == 0 else "best")

mse_a, mse_b = [np.mean(e**2) for e in errors]
print(f"one test set, h = {HORIZON}: MSE of A {mse_a:.3f}, MSE of B {mse_b:.3f}")
print(f"mean differential {mean:.3f}, lag-1 autocorrelation of d {one['lag-1 autocorrelation'][0]:.2f}")
print(f"{'':<22}{'p-value':>8}   rejection rate at h = 1, {HORIZON}, 12")
for name, p in one["p"].items():
    rates = [rejected[name][h - 1] for h in (1, HORIZON, 12)]
    print(f"{name:<22}{p[0]:>8.3f}   " + "  ".join(f"{r:5.1%}" for r in rates))
plt.show()
