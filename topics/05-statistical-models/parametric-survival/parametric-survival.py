"""Hazard functions & parametric survival (AFT models).

Simulates a two-group trial that ends early, fits three accelerated failure
time models to the censored data and extrapolates beyond the follow-up.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.stats import gumbel_l, logistic, norm

# --- knobs (same as on the page) ---------------------------------------
TRUE_FAMILY = "log-logistic"   # Weibull, log-logistic, log-normal
SHOWN_FIT = "Weibull"          # the fitted family drawn over the Kaplan-Meier curves
SIGMA = 0.5                    # spread of log time (Weibull shape k = 1 / SIGMA)
TIME_RATIO = 1.6               # treatment multiplies every survival time by this
FOLLOW_UP = 5.0                # years until the study ends
N = 200                        # patients per group
TRIALS = 0                     # e.g. 200: how often does AIC pick the true family? (slow)
SEED = 2

T_MAX, MEDIAN = 15, 3          # years shown; median survival of the control group
FAMILIES = {"Weibull": gumbel_l, "log-logistic": logistic, "log-normal": norm}   # law of the noise in log T


def simulate(rng):
    """log T = mu + beta * treated + sigma * noise; censored by the end of the study or by drop-out."""
    law = FAMILIES[TRUE_FAMILY]
    treated = np.repeat([0, 1], N)
    log_t = true_mu + np.log(TIME_RATIO) * treated + SIGMA * law.rvs(size=2 * N, random_state=rng)
    censor = np.minimum(FOLLOW_UP, rng.exponential(25, 2 * N))
    return np.minimum(np.exp(log_t), censor), np.exp(log_t) <= censor, treated


def fit(time, event, treated, law):
    """Maximum likelihood: the density for events, the survival probability for censored patients."""
    y = np.log(time)

    def negative_loglik(params):
        mu, beta, log_sigma = params
        w = np.clip((y - mu - beta * treated) / np.exp(log_sigma), -700, 50)   # avoid overflow on wild steps
        return -np.where(event, law.logpdf(w) - log_sigma - y, law.logsf(w)).sum()

    best = minimize(negative_loglik, [y.mean(), 0, 0], method="BFGS")
    mu, beta, log_sigma = best.x
    return {"mu": mu, "beta": beta, "sigma": np.exp(log_sigma), "law": law, "aic": 2 * 3 + 2 * best.fun}


def survival(m, t, treated=0):
    return m["law"].sf((np.log(t) - m["mu"] - m["beta"] * treated) / m["sigma"])


def hazard(m, t, treated=0):
    w = (np.log(t) - m["mu"] - m["beta"] * treated) / m["sigma"]
    return np.exp(m["law"].logpdf(w) - m["law"].logsf(w)) / (m["sigma"] * t)


def kaplan_meier(time, event):
    order = np.argsort(time)
    at_risk = len(time) - np.arange(len(time))
    return np.r_[0, time[order]], np.r_[1, np.cumprod(1 - event[order] / at_risk)]


# --- compute ------------------------------------------------------------
true_mu = np.log(MEDIAN) - SIGMA * FAMILIES[TRUE_FAMILY].ppf(0.5)
truth = {"mu": true_mu, "beta": np.log(TIME_RATIO), "sigma": SIGMA, "law": FAMILIES[TRUE_FAMILY]}
rng = np.random.default_rng(SEED)
time, event, treated = simulate(rng)
fits = {name: fit(time, event, treated, law) for name, law in FAMILIES.items()}
shown = fits[SHOWN_FIT]
best_aic = min(m["aic"] for m in fits.values())

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 7.5), sharex=True, layout="constrained")
t = np.linspace(0.05, T_MAX, 400)
for group, color, name in [(0, "C1", "control"), (1, "C6", "treated")]:
    top.step(*kaplan_meier(time[treated == group], event[treated == group]), where="post", color=color, alpha=0.6)
    top.plot(t, survival(shown, t, group), color=color, lw=2.5, label=f"{name}: Kaplan–Meier and {SHOWN_FIT} fit")
    top.plot(t, survival(truth, t, group), "k--", lw=1, label="truth" if group else None)
for level in (0.75, 0.5, 0.25):      # the treated curve is the control curve stretched sideways
    start = np.exp(shown["mu"] + shown["sigma"] * shown["law"].isf(level))
    top.annotate("", (start * np.exp(shown["beta"]), level), (start, level), arrowprops=dict(arrowstyle="->", lw=1.3))
for (name, m), color in zip(fits.items(), ["C0", "C3", "C2"]):
    bottom.plot(t, hazard(m, t), color=color, lw=2.8 if name == SHOWN_FIT else 1.8, label=f"{name} fit")
bottom.plot(t, hazard(truth, t), "k--", lw=1.4, label="true hazard")
for a in (top, bottom):
    a.axvspan(FOLLOW_UP, T_MAX, color="0.5", alpha=0.12)
    a.legend(loc="upper right")
top.set(title=f"true family: {TRUE_FAMILY} (grey: no data, extrapolation only)", ylabel="fraction event-free", ylim=(0, 1.02))
bottom.set(xlabel="years", ylabel="hazard of the control group (per year)", xlim=(0, T_MAX),
           ylim=(0, min(2.5, 1.5 * hazard(truth, t[8:]).max())))

print(f"censored {1 - event.mean():.0%};  control group alive at {T_MAX} years, truth: {survival(truth, T_MAX):.1%}")
print(f"{'fit':<14}{'AIC - best':>11}{'time ratio':>12}{'alive at ' + str(T_MAX) + ' y':>16}")
for name, m in fits.items():
    print(f"{name:<14}{m['aic'] - best_aic:>11.1f}{np.exp(m['beta']):>12.2f}{survival(m, T_MAX):>16.2%}")
w = fits["Weibull"]
print(f"Weibull hazard ratio exp(-beta/sigma) = {np.exp(-w['beta'] / w['sigma']):.2f}")
if TRIALS:
    wins = dict.fromkeys(FAMILIES, 0)
    for _ in range(TRIALS):
        data = simulate(rng)
        wins[min(FAMILIES, key=lambda name: fit(*data, FAMILIES[name])["aic"])] += 1
    print("AIC picks", ", ".join(f"{name} {n / TRIALS:.0%}" for name, n in wins.items()))
plt.show()
