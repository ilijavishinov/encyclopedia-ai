"""Instrumental variables.

A lottery Z shifts schooling T but touches pay Y only through T. Compares
ordinary regression with the instrumental-variable estimate over many studies.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BETA = 0.5          # true effect of T on Y
CONFOUNDING = 1.0   # effect of the hidden cause U on both T and Y
STRENGTH = 1.5      # pi: how far the instrument moves T
VIOLATION = 0.0     # delta: direct effect of Z on Y (should be 0)
N = 400
REPEATS = 4000
SEED = 3


def simulate(rng):
    z = np.arange(N) % 2                     # a lottery: half win, half lose
    u = rng.normal(size=N)                   # hidden cause
    t = STRENGTH * (z - 0.5) + CONFOUNDING * u + rng.normal(size=N)
    y = BETA * t + CONFOUNDING * u + VIOLATION * (z - 0.5) + rng.normal(0, 0.7, N)
    return z, t, y


def estimate(z, t, y):
    won = z == 1
    first_stage = t[won].mean() - t[~won].mean()
    reduced_form = y[won].mean() - y[~won].mean()
    iv = reduced_form / first_stage

    dt, dy = t - t.mean(), y - y.mean()
    ols = dt @ dy / (dt @ dt)

    # variance of a difference between two means of N/2 observations is 4 s² / N
    within = t - np.where(won, t[won].mean(), t[~won].mean())
    F = first_stage**2 / (within @ within / (N - 2) * 4 / N)
    residual = dy - iv * dt
    se = np.sqrt(residual @ residual / (N - 2) * 4 / N) / abs(first_stage)
    return dict(ols=ols, iv=iv, se=se, F=F, first_stage=first_stage, reduced_form=reduced_form)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
z, t, y = simulate(rng)
one = estimate(z, t, y)
runs = [estimate(*simulate(rng)) for _ in range(REPEATS)]
ols, iv, se = (np.array([r[k] for r in runs]) for k in ("ols", "iv", "se"))
low, median, high = np.quantile(iv, [0.05, 0.5, 0.95])

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
for g, color in [(0, "C0"), (1, "C1")]:
    left.scatter(t[z == g], y[z == g], s=10, alpha=0.35, color=color, lw=0)
    left.scatter(t[z == g].mean(), y[z == g].mean(), s=130, color=color, edgecolor="k", zorder=4,
                 label=f"average of everyone with Z = {g}")
edge = np.array([t.min(), t.max()])
for slope, style, name in [(one["ols"], "C7-", "OLS"), (one["iv"], "C2-", "IV: through the averages"),
                           (BETA, "k--", "true effect")]:
    left.plot(edge, y.mean() + slope * (edge - t.mean()), style, lw=2.2, label=f"{name}, slope {slope:.2f}")
left.set(title="one study", xlabel="treatment T (schooling)", ylabel="outcome Y (pay)")
left.legend(loc="upper left")

spread = np.ptp(np.quantile(iv, [0.02, 0.98]))
reach = max(0.5, 1.4 * abs(ols.mean() - BETA), min(4, 0.65 * spread)) + 0.2
bins = np.linspace(BETA - reach, BETA + reach, 71)
right.hist(iv, bins, density=True, color="C2", alpha=0.75, label="IV")
height = right.get_ylim()[1]
counts = np.histogram(ols, bins)[0]
right.bar(bins[:-1], counts / counts.max() * 0.8 * height, np.diff(bins), align="edge", color="C7",
          alpha=0.55, label="OLS (height rescaled)")
right.axvline(BETA, color="k", ls="--", label="true effect")
right.set(title=f"{REPEATS} repeated studies", xlabel="estimated effect", ylabel="density")
right.legend()

print(f"true effect                {BETA:.2f}")
print(f"OLS slope                  {one['ols']:.2f}")
print(f"IV = reduced / first stage {one['reduced_form']:.2f} / {one['first_stage']:.2f} = {one['iv']:.2f}")
print(f"first-stage F              {one['F']:.1f}" + ("  (weak)" if one["F"] < 10 else ""))
print(f"repeats: OLS mean          {ols.mean():.2f}")
print(f"repeats: IV median         {median:.2f}, middle 90% from {low:.2f} to {high:.2f}")
print(f"95% interval covers truth  {np.mean(abs(iv - BETA) < 1.96 * se):.1%}")
print(f"large-sample IV limit      {BETA + VIOLATION / STRENGTH:.2f}  (= beta + delta / pi)")
plt.show()
