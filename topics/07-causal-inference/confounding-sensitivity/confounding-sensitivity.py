"""Sensitivity analysis for unmeasured confounding: how strong would a hidden confounder have to be?

Simulates an observational study with a hidden confounder, fits the regression with the measured covariates and
draws the omitted-variable-bias contours in partial-R² form, with the robustness value and covariate benchmarks.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --- knobs (same as on the page) ---------------------------------------
STRENGTH = 1.0            # real strength of the hidden confounder in the simulated world (0 .. 2)
R2DZ = 0.05               # your hypothetical confounder: partial R² with the treatment (0 .. 0.6)
R2YZ = 0.05               # ... and with the outcome (0 .. 0.6)
BENCH = "prior earnings"  # benchmark covariate: "prior earnings" or "age"
N = 600                   # people in the study
TRUE_EFFECT = 1.0         # effect of the course on earnings (thousands)
SEED = 1


def resid(v, *cols):
    """What is left of v after a least-squares fit on an intercept and the given columns."""
    X = np.column_stack([np.ones(len(v)), *cols])
    return v - X @ np.linalg.lstsq(X, v, rcond=None)[0]


def partial_r2(a, b, *cols):
    """Share of a's leftover variance (after cols) explained by b's leftover."""
    ra, rb = resid(a, *cols), resid(b, *cols)
    return (ra @ rb) ** 2 / (ra @ ra) / (rb @ rb)


def adjusted(est, se, df, r2dz, r2yz):
    """Estimate and its t-value after removing a confounder with these partial R² (assumed to push towards 0)."""
    r2yz = np.minimum(r2yz, 0.999)
    bias = se * np.sqrt(df) * np.sqrt(r2yz * r2dz / (1 - r2dz))
    se_adj = se * np.sqrt((1 - r2yz) / (1 - r2dz) * df / (df - 1))
    return est - np.sign(est) * bias, se_adj


# --- a simulated observational study -----------------------------------
rng = np.random.default_rng(SEED)
earn, age, motivation = rng.normal(size=(3, N))           # motivation is never recorded
d = (-0.5 * earn + 0.3 * age + 0.6 * STRENGTH * motivation + rng.normal(size=N) > 0).astype(float)
y = TRUE_EFFECT * d + 0.8 * earn + 0.5 * age + 1.0 * STRENGTH * motivation + 1.5 * rng.normal(size=N)

# --- step 1: the regression with what was measured ---------------------
rd, ry = resid(d, earn, age), resid(y, earn, age)
est = (rd @ ry) / (rd @ rd)
df = N - 4                                                # intercept, treatment and two covariates
se = np.sqrt(np.sum((ry - est * rd) ** 2) / df / (rd @ rd))
t = est / se
f = t / np.sqrt(df)                                       # partial Cohen's f of the treatment
rv = 0.5 * (np.sqrt(f**4 + 4 * f**2) - f**2)              # equal strength that moves the estimate to 0
tcrit = stats.t.ppf(0.975, df - 1)
grid = np.linspace(0, 0.99, 2000)                         # equal strength that removes significance
e_grid, s_grid = adjusted(est, se, df, grid, grid)
rv_sig = grid[np.argmax(e_grid / s_grid < tcrit)]

# --- step 2: benchmarks, k times as strong as one measured covariate ---
xj, xo = (earn, age) if BENCH == "prior earnings" else (age, earn)
r2dxj, r2yxj = partial_r2(d, xj, xo), partial_r2(y, xj, d, xo)
bench = []
for k in (1, 2, 3):
    bdz = k * r2dxj / (1 - r2dxj)
    r2zxj = k * r2dxj**2 / ((1 - k * r2dxj) * (1 - r2dxj))
    if bdz < 1 and r2zxj < 1:
        byz = min(1.0, ((np.sqrt(k) + np.sqrt(r2zxj)) / np.sqrt(1 - r2zxj)) ** 2 * r2yxj / (1 - r2yxj))
        bench.append((k, bdz, byz, *adjusted(est, se, df, bdz, byz)))

# --- the oracle: we simulated the confounder, so we can adjust for it ---
true_dz, true_yz = partial_r2(d, motivation, earn, age), partial_r2(y, motivation, d, earn, age)
ru = resid(d, earn, age, motivation)
yu = resid(y, earn, age, motivation)
oracle = (ru @ yu) / (ru @ ru)
oracle_se = np.sqrt(np.sum((yu - oracle * ru) ** 2) / (N - 5) / (ru @ ru))

# --- draw ---------------------------------------------------------------
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.8), width_ratios=[1.25, 1], layout="constrained")
top = min(1.0, max(0.6, 1.1 * max([true_dz, true_yz] + [b[2] for b in bench])))
A, B = np.meshgrid(np.linspace(0, top, 300), np.linspace(0, top * 0.999, 300))
est_map, se_map = adjusted(est, se, df, np.minimum(A, 0.999), B)
im = ax.contourf(A, B, est_map, levels=np.linspace(-abs(est), abs(est), 21), cmap="RdBu_r", extend="both")
fig.colorbar(im, ax=ax, label="adjusted estimate")
ax.contour(A, B, est_map, levels=[0], colors="k", linewidths=2.2)
ax.contour(A, B, est_map / se_map, levels=[tcrit], colors="k", linewidths=1.4, linestyles="--")
ax.plot([0, top], [0, top], color="0.6", lw=0.8)
ax.plot(rv, rv, "o", ms=8, mfc="white", mec="k", label=f"robustness value {rv:.3f}")
ax.plot(R2DZ, R2YZ, "s", color="C6", ms=8, label="your confounder Z")
for k, bdz, byz, *_ in bench:
    ax.plot(bdz, byz, "D", color="C3", ms=7)
    ax.annotate(f"{k}× {BENCH}", (min(bdz, 0.9 * top), min(byz, 0.97 * top)), xytext=(7, -4), textcoords="offset points")
ax.plot(true_dz, true_yz, "*", mfc="C2", mec="k", ms=15, label="the real hidden confounder")
ax.set(xlabel="partial R² of confounder with treatment", ylabel="partial R² of confounder with outcome",
       xlim=(0, top), ylim=(0, top), title="solid: estimate = 0; dashed: not significant")
ax.legend(loc="upper right", fontsize=8)
ax.grid(False)

rows = [("measured covariates only", est, se, "C0"), ("your confounder Z", *adjusted(est, se, df, R2DZ, R2YZ), "C6")]
rows += [(f"{k}× {BENCH}", e, s if byz < 0.999 else 0, "C3") for k, _, byz, e, s in bench]
rows += [("adjusted for the real confounder", oracle, oracle_se, "C2")]
for i, (name, e, s, c) in enumerate(rows):
    bx.errorbar(e, i, xerr=1.96 * s, fmt="o", color=c, ms=7, capsize=4, lw=2)
bx.axvline(TRUE_EFFECT, color="k", ls="--", label="true effect")
bx.axvline(0, color="0.6", lw=0.8)
bx.set_yticks(range(len(rows)), [r[0] for r in rows])
bx.invert_yaxis()
bx.set(xlabel="effect of the course on earnings (thousands)", title="estimates with 95% intervals")
bx.legend(loc="lower right")

print(f"estimate            {est:.3f} (se {se:.3f}, t {t:.2f}, df {df})")
print(f"robustness value    {rv:.3f} (to zero), {rv_sig:.3f} (to non-significance)")
print(f"your Z              adjusted estimate {rows[1][1]:.3f}")
for k, bdz, byz, e, _ in bench:
    print(f"{k}x {BENCH:<15} R2dz {bdz:.3f}, R2yz {byz:.3f} -> adjusted {e:.3f}")
print(f"real confounder     R2dz {true_dz:.3f}, R2yz {true_yz:.3f} -> adjusted {oracle:.3f} (truth {TRUE_EFFECT})")
print(f"bias formula check  {adjusted(est, se, df, true_dz, true_yz)[0]:.6f} vs {oracle:.6f}")
plt.show()
