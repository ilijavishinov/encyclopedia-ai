"""t-tests: one-sample, pooled, Welch and paired.

Runs the chosen test on one simulated data set, then repeats the study thousands
of times to see how often each version of the test declares a difference.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, t as t_dist

# --- knobs (same as on the page) ---------------------------------------
TEST = "Welch"       # "one-sample", "pooled", "Welch" or "paired"
DIFFERENCE = 0.8     # true difference, in units of A's noise; 0 shows the false-alarm rate
N_A = 12             # size of group A, or the number of pairs
N_B = 20
NOISE_RATIO = 1.5    # noise of B divided by noise of A
CORRELATION = 0.8    # between the two measurements of a pair (paired only)
SEED = 4
STUDIES = 4000       # simulated studies for the bar chart


def simulate(studies, rng):
    """Arrays A and B with one study per row."""
    a = rng.normal(size=(studies, N_A))
    if TEST == "one-sample":
        return a + DIFFERENCE, None
    if TEST == "paired":     # B shares part of A's noise
        noise = CORRELATION * a + np.sqrt(1 - CORRELATION**2) * rng.normal(size=a.shape)
    else:
        noise = rng.normal(size=(studies, N_B))
    return a, DIFFERENCE + NOISE_RATIO * noise


def one_sample(x):
    """Returns the mean, its standard error and the degrees of freedom."""
    n = x.shape[1]
    return x.mean(1), x.std(1, ddof=1) / np.sqrt(n), n - 1


def pooled(a, b):
    n, m = a.shape[1], b.shape[1]
    variance = ((n - 1) * a.var(1, ddof=1) + (m - 1) * b.var(1, ddof=1)) / (n + m - 2)
    return b.mean(1) - a.mean(1), np.sqrt(variance * (1 / n + 1 / m)), n + m - 2


def welch(a, b):
    va, vb = a.var(1, ddof=1) / a.shape[1], b.var(1, ddof=1) / b.shape[1]   # squared standard errors
    df = (va + vb)**2 / (va**2 / (a.shape[1] - 1) + vb**2 / (b.shape[1] - 1))
    return b.mean(1) - a.mean(1), np.sqrt(va + vb), df


def all_tests(a, b):
    """Every test that applies to this design: name -> (difference, standard error, df)."""
    if TEST == "one-sample":
        return {"one-sample": one_sample(a)}
    tests = {"pooled": pooled(a, b), "Welch": welch(a, b)}
    if TEST == "paired":
        tests["paired"] = one_sample(b - a)   # a one-sample test on the differences
    return tests


def p_value(difference, se, df):
    return 2 * t_dist.sf(np.abs(difference / se), df)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
a, b = simulate(1, rng)
difference, se, df = (np.atleast_1d(v)[0] for v in all_tests(a, b)[TEST])
t, p = difference / se, p_value(difference, se, df)
half_width = t_dist.ppf(0.975, df) * se

results = all_tests(*simulate(STUDIES, rng))
rejected = {name: (p_value(*r) < 0.05).mean() for name, r in results.items()}
if TEST == "one-sample":      # what happens if the estimated noise is treated as known
    d, s, _ = results["one-sample"]
    rejected["normal 1.96"] = (np.abs(d / s) > 1.96).mean()

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["data", "data"], ["t", "rates"]], figsize=(9, 7), layout="constrained")
groups = {"group A": a[0]}
if b is not None:
    groups["group B"] = b[0]
if TEST == "paired":
    groups["difference B − A"] = b[0] - a[0]
    ax["data"].plot([0, 1], np.vstack([a[0], b[0]]), color="0.7", lw=0.8, zorder=0)
for i, (x, color) in enumerate(zip(groups.values(), ["C1", "C0", "C2"])):
    jitter = rng.uniform(-0.08, 0.08, len(x)) * (TEST != "paired" or i == 2)
    ax["data"].scatter(i + jitter, x, color=color, alpha=0.75)
    mean, error, dof = (np.atleast_1d(v)[0] for v in one_sample(x[None]))
    ax["data"].errorbar(i + 0.2, mean, t_dist.ppf(0.975, dof) * error, fmt="ko", capsize=4)
ax["data"].axhline(0, color="0.6", ls="--", lw=1)
ax["data"].set_xticks(range(len(groups)), groups)
ax["data"].set(title="one study (black: mean with 95% interval)", ylabel="measurement")

grid = np.linspace(-max(5, abs(t) + 1), max(5, abs(t) + 1), 500)
curve = t_dist.pdf(grid, df)
ax["t"].plot(grid, norm.pdf(grid), "--", color="0.6", label="normal")
ax["t"].plot(grid, curve, "C0", lw=2, label=f"t with {df:.1f} df")
ax["t"].fill_between(grid, curve, where=abs(grid) >= abs(t), color="C7", alpha=0.4, label=f"p = {p:.4f}")
ax["t"].axvline(t, color="C7")
ax["t"].set(title="where t falls if there is no difference", xlabel="t")
ax["t"].legend(loc="upper left")

bars = ax["rates"].bar(list(rejected), list(rejected.values()), 0.55, color=["C3", "C0", "C2"][:len(rejected)])
ax["rates"].bar_label(bars, fmt="{:.1%}")
ax["rates"].axhline(0.05, color="k", ls="--", lw=1)
ax["rates"].set(title=f"studies with p < 0.05 ({'power' if DIFFERENCE else 'false alarms'})", ylim=(0, 1.1))
if max(rejected.values()) < 0.45:
    ax["rates"].set_ylim(0, 0.5)

print(f"{TEST} t-test")
print(f"difference {difference:.3f}, standard error {se:.3f}")
print(f"t = {t:.2f} with {df:.1f} degrees of freedom, p = {p:.4f}")
print(f"95% interval {difference - half_width:.2f} to {difference + half_width:.2f}")
print("share of studies with p < 0.05:")
for name, share in rejected.items():
    print(f"  {name:<12}{share:.1%}")
plt.show()
