"""Weibull distribution: failure times and the weakest link.

Runs a life test on identical units, measures survival and hazard from the failures, and reads the
shape k off the engineer's Weibull plot.
"""
from math import gamma

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
K = 1.5          # shape: < 1 infant mortality, 1 constant hazard, > 1 wear-out (0.3 to 5)
LAM = 1.0        # scale: the time by which 63.2% have failed (0.5 to 3)
UNITS = 200      # units on test (20 to 400)
DURATION = 1.0   # fraction of the full test that is run; 0.3 = pressing pause early (censoring)
SEED = 31
WINDOWS = 12     # time windows used to measure the hazard


def survival(t):
    return np.exp(-(t / LAM) ** K)


def hazard(t):
    """Failure rate among the units still working: density / survival."""
    return K / LAM * (t / LAM) ** (K - 1)


def quantile(p):
    """Time by which a fraction p has failed (inverse of 1 - survival)."""
    return LAM * (-np.log(1 - p)) ** (1 / K)


def measured_hazard(life, edges):
    """Failures in each window / total running time of all units in that window."""
    alive = np.array([(life > a).sum() for a in edges])
    enough = alive[:-1] >= 5                        # too few units left: pure noise
    running = np.diff([np.minimum(life, e).sum() for e in edges])
    rate = (alive[:-1] - alive[1:]) / np.maximum(running, 1e-12)
    return np.where(enough, rate, np.nan)


def weibull_plot(failures, n):
    """ln(-ln S) against ln t, with S from median ranks, and the least-squares line through it."""
    rank = np.arange(1, len(failures) + 1)
    x, y = np.log(failures), np.log(-np.log(1 - (rank - 0.3) / (n + 0.4)))
    slope = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    return x, y, slope, np.exp(x.mean() - y.mean() / slope)   # the line crosses 0 at ln(lambda)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
life = quantile(rng.uniform(size=UNITS))            # inverse-CDF sampling
full_test = quantile(0.996)
now = DURATION * full_test
failures = np.sort(life[life <= now])
working = UNITS - len(failures)
x, y, fit_k, fit_lam = weibull_plot(failures, UNITS)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["units", "units"], ["survival", "hazard"], ["weibull", "weibull"]],
                             figsize=(9, 8.5), height_ratios=[0.5, 1.2, 1.2], layout="constrained")
columns = int(np.ceil(np.sqrt(UNITS * 8)))
row, column = np.divmod(np.arange(UNITS), columns)
failed = life <= now
ax["units"].scatter(column[~failed], -row[~failed], marker="s", s=34, color="C2", label="working")
ax["units"].scatter(column[failed], -row[failed], marker="s", s=34, color="C7", alpha=0.35, label="failed")
ax["units"].set(title=f"t = {now:.2f}: {working} of {UNITS} units still working", aspect="equal")
ax["units"].axis("off")
ax["units"].legend(loc="center left", bbox_to_anchor=(1, 0.5))

t = np.linspace(full_test / 400, full_test, 300)
ax["survival"].plot(t, survival(t), color="C0", lw=2.2, label="Weibull S(t)")
ax["survival"].step(np.r_[0, failures, now], np.r_[UNITS - np.arange(len(failures) + 1), working] / UNITS,
                    where="post", color="k", label="observed fraction working")
ax["survival"].axvline(LAM, color="0.6", ls=":", label="t = λ: 36.8% left")
ax["survival"].set(title="survival", xlabel="time t", ylabel="S(t)", xlim=(0, full_test), ylim=(0, 1.05))
ax["survival"].legend()

edges = np.linspace(0, full_test, WINDOWS + 1)
measured = measured_hazard(life, edges[edges <= now + 1e-9])
top = max(hazard(full_test / 24), hazard(full_test))
ax["hazard"].bar(edges[:len(measured)] + edges[1] / 2, measured, edges[1] * 0.9, color="C1", alpha=0.35,
                 label="measured per window")
ax["hazard"].plot(t, hazard(t), "--", color="C1", label="Weibull h(t)")
ax["hazard"].set(title="hazard", xlabel="time t", ylabel="failures per unit time", xlim=(0, full_test),
                 ylim=(0, 1.35 * top))
ax["hazard"].legend(loc="upper left" if K > 1 else "upper right")

line = np.array([np.log(quantile(0.5 / UNITS)) - 0.3, np.log(full_test) + 0.2])
ax["weibull"].plot(x, y, "k.", ms=6, label="failures (median ranks)")
ax["weibull"].plot(line, K * (line - np.log(LAM)), "--", color="C0", label=f"true line, slope k = {K}")
ax["weibull"].plot(line, fit_k * (line - np.log(fit_lam)), color="C1", label=f"fitted, slope {fit_k:.2f}")
ax["weibull"].set(title="Weibull plot", xlabel="ln t", ylabel="ln(−ln S)", xlim=line, ylim=(-7, 2.2))
ax["weibull"].legend(loc="lower right")

print(f"units working      {working} / {UNITS} at t = {now:.2f}")
print(f"fitted k           {fit_k:.2f}   (true {K})")
print(f"fitted lambda      {fit_lam:.2f}   (true {LAM})")
print(f"mean life          {LAM * gamma(1 + 1 / K):.3f}")
print(f"B10 life           {quantile(0.1):.3f}   (10% have failed)")
print(f"hazard at t = λ    {hazard(LAM):.2f}")
plt.show()
