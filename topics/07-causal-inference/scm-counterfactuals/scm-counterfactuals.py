"""Structural causal models & counterfactuals: abduction, action, prediction.

A small SCM (severity -> treatment -> recovery) with a patient's luck in the treated and untreated world correlated
by RHO. Computes the observational, interventional and counterfactual answers for one patient, and the
probabilities of necessity and sufficiency against the Tian-Pearl bounds for every noise correlation.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --- knobs (same as on the page) ---------------------------------------
RHO = 1.0                        # correlation of a patient's luck with and without treatment, -1 .. 1
BETA = 1.0                       # treatment effect on the recovery score, 0 .. 2
ALPHA = 1.0                      # confounding: sicker patients are treated more often, 0 .. 2
PATIENT = dict(z=0.8, x=1, y=1)  # severity, treated?, recovered?
MU, GAMMA = 0.2, 1.0             # baseline and effect of severity in the recovery equation
Phi, phi = stats.norm.cdf, stats.norm.pdf
U = np.linspace(-9, 9, 4001)     # grid for one noise term


def threshold(z, x):
    """Recovery Y_x = 1 exactly when the luck U_x exceeds this value."""
    return GAMMA * z - MU - BETA * x


def other_world(u, t_other, rho):
    """P(U_other > t_other | U_this = u) for standard normals with correlation rho."""
    if abs(rho) > 0.999:
        return (np.sign(rho) * u > t_other).astype(float)
    return 1 - Phi((t_other - rho * u) / np.sqrt(1 - rho**2))


def counterfactual(p, x_new, rho):
    """Abduction (keep the luck consistent with what happened), action (set X), prediction."""
    if x_new == p["x"]:
        return float(p["y"])
    t = threshold(p["z"], p["x"])
    keep = (U > t) if p["y"] else (U <= t)                 # abduction: luck values that fit the evidence
    w = phi(U) * keep
    return np.trapezoid(w * other_world(U, threshold(p["z"], x_new), rho), U) / np.trapezoid(w, U)


def population(rho):
    """Integrate over severity: observed shares, experimental recovery rates, PN, PS and their bounds."""
    z = np.linspace(-5, 5, 161)
    wz = phi(z) * (z[1] - z[0])
    e, t1, t0 = Phi(ALPHA * z), threshold(z, 1), threshold(z, 0)
    # q(z) = P(Y_1 = 1, Y_0 = 0 | z) = P(U_1 > t1, U_0 < t0)
    q = np.array([np.trapezoid(phi(U) * (U > a) * (1 - other_world(U, b, rho)), U) for a, b in zip(t1, t0)])
    x1y1, x0y0 = np.sum(wz * e * (1 - Phi(t1))), np.sum(wz * (1 - e) * Phi(t0))
    x0y1, y1, y0 = np.sum(wz * (1 - e) * (1 - Phi(t0))), np.sum(wz * (1 - Phi(t1))), np.sum(wz * (1 - Phi(t0)))
    py = x1y1 + x0y1
    return dict(pn=np.sum(wz * e * q) / x1y1, ps=np.sum(wz * (1 - e) * q) / x0y0,
                pn_bounds=(max(0, (py - y0) / x1y1), min(1, (1 - y0 - x0y0) / x1y1)),
                ps_bounds=(max(0, (y1 - py) / x0y0), min(1, (y1 - x1y1) / x0y0)),
                ate=y1 - y0, obs1=x1y1 / np.sum(wz * e), obs0=x0y1 / np.sum(wz * (1 - e)))


x_new = 1 - PATIENT["x"]
cf = counterfactual(PATIENT, x_new, RHO)
interventional = 1 - Phi(threshold(PATIENT["z"], x_new))
pop = population(RHO)
observational = pop["obs1"] if x_new else pop["obs0"]
rhos = np.linspace(-1, 1, 21)
curves = [population(r) for r in rhos]

# --- draw ---------------------------------------------------------------
fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(13, 4.2), width_ratios=[1, 0.8, 1.2], layout="constrained")
g0, g1 = np.meshgrid(np.linspace(-3.5, 3.5, 300), np.linspace(-3.5, 3.5, 300))
s = np.sqrt(max(1e-6, 1 - RHO**2))
t, t_new = threshold(PATIENT["z"], PATIENT["x"]), threshold(PATIENT["z"], x_new)
dens = np.exp(-(g0**2 - 2 * RHO * g0 * g1 + g1**2) / (2 * s**2))
u_seen, u_other = (g1, g0) if PATIENT["x"] else (g0, g1)
fits = (u_seen > t) if PATIENT["y"] else (u_seen <= t)
recovers = u_other > t_new
if abs(RHO) < 0.999:
    ax.contour(g0, g1, dens, levels=5, colors="0.6", linewidths=0.8)
    ax.contourf(g0, g1, np.where(fits, np.where(recovers, 1.0, -1.0), np.nan) * np.sqrt(dens), levels=20, cmap="RdYlGn")
else:
    d = np.linspace(-3.4, 3.4, 400)                    # all mass on one line: colour it piece by piece
    l0, l1 = d, np.sign(RHO) * d
    seen, other = (l1, l0) if PATIENT["x"] else (l0, l1)
    ok = (seen > t) if PATIENT["y"] else (seen <= t)
    for mask, c, w in [(~ok, "0.6", 1.5), (ok & (other > t_new), "C2", 5), (ok & (other <= t_new), "C3", 5)]:
        ax.plot(np.where(mask, l0, np.nan), np.where(mask, l1, np.nan), color=c, lw=w)
seen_line = ax.axhline if PATIENT["x"] else ax.axvline
seen_line(t, color="k", lw=2, label="what was observed")
(ax.axhline if x_new else ax.axvline)(t_new, color="k", ls="--", label="recovers in the other world beyond")
ax.set(xlabel="U0: luck without treatment", ylabel="U1: luck with treatment", aspect="equal",
       title=f"abduction (ρ = {RHO}): green = would recover")
ax.legend(loc="lower left", fontsize=8)
ax.grid(False)

vals = [observational, interventional, cf]
bx.bar(["observational", "interventional", "counter-\nfactual"], vals, color=["0.6", "C6", "C2"])
for i, v in enumerate(vals):
    bx.text(i, v + 0.02, f"{v:.2f}", ha="center")
bx.set(ylim=(0, 1.08), ylabel=f"P(recover {'with' if x_new else 'without'} treatment)", title="three answers")

for key, c in [("pn", "C0"), ("ps", "C1")]:
    lo, hi = curves[0][key + "_bounds"]
    cx.axhspan(lo, hi, color=c, alpha=0.12)
    cx.plot(rhos, [o[key] for o in curves], color=c, lw=2.5, label=f"{key.upper()} (bounds {lo:.2f}-{hi:.2f})")
cx.axvline(RHO, color="k", ls=":", lw=1)
cx.set(xlabel="noise correlation ρ", ylabel="probability", ylim=(0, 1.02), title="probabilities of causation")
cx.legend(loc="lower left")

print(f"patient            z = {PATIENT['z']}, x = {PATIENT['x']}, y = {PATIENT['y']}; question: do(X = {x_new})")
print(f"observational      {observational:.3f}")
print(f"interventional     {interventional:.3f}")
print(f"counterfactual     {cf:.3f}")
print(f"PN, PS             {pop['pn']:.3f}, {pop['ps']:.3f}   (bounds {pop['pn_bounds'][0]:.2f}-{pop['pn_bounds'][1]:.2f},"
      f" {pop['ps_bounds'][0]:.2f}-{pop['ps_bounds'][1]:.2f})")
print(f"ATE vs naive       {pop['ate']:.3f} vs {pop['obs1'] - pop['obs0']:.3f}")

# the primer's linear example: abduction, action, prediction by hand
x, h, y = 0.5, 1.0, 1.5
u_x, u_h, u_y = x, h - 0.5 * x, y - 0.7 * x - 0.4 * h
print(f"primer example     U = ({u_x}, {u_h}, {u_y}); Y had H = 2: {0.7 * u_x + 0.4 * 2 + u_y:.2f}")
plt.show()
