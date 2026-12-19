"""Competing risks: cumulative incidence and Fine-Gray.

Patients either relapse or die first. The script compares the naive
"1 - Kaplan-Meier" with the correct incidence and fits two kinds of hazard ratio.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
RELAPSE_HAZARD = 0.10      # control group, per year
DEATH_HAZARD = 0.15        # control group, per year
TREAT_RELAPSE = 1.0        # treatment multiplies the relapse hazard by this
TREAT_DEATH = 0.3          # treatment multiplies the death hazard by this
N = 1000                   # patients per group
SEED = 1
HORIZON = 10               # years

rng = np.random.default_rng(SEED)
RATES = np.array([[RELAPSE_HAZARD, DEATH_HAZARD],
                  [RELAPSE_HAZARD * TREAT_RELAPSE, DEATH_HAZARD * TREAT_DEATH]])   # rows: control, treated


def simulate():
    """First event after an exponential wait; its cause is a coin flip weighted by the two hazards."""
    group = np.repeat([0, 1], N)
    total = RATES[group].sum(1)
    t = rng.exponential(1 / total)
    cause = np.where(rng.uniform(size=2 * N) < RATES[group, 0] / total, 1, 2)
    censor = rng.uniform(5, 12, 2 * N)               # patients joined the study at different times
    return group, np.minimum(t, censor), np.where(t <= censor, cause, 0), censor


def incidence(time, cause):
    """Aalen-Johansen incidence of both causes, and the naive 1 - KM that censors the other cause."""
    order = np.argsort(time)
    cause = cause[order]
    at_risk = len(time) - np.arange(len(time))
    event_free = np.cumprod(1 - (cause > 0) / at_risk)
    just_before = np.r_[1, event_free[:-1]]          # must still be event-free to fail now
    correct = [np.cumsum(just_before * (cause == k) / at_risk) for k in (1, 2)]
    naive = [1 - np.cumprod(1 - (cause == k) / at_risk) for k in (1, 2)]
    return time[order], correct, naive


def cox_hazard_ratio(time, event, group):
    """Cox regression on one yes/no covariate: Newton's method on the partial likelihood."""
    order = np.argsort(-time)
    event, group = event[order], group[order]
    n1, n0 = np.cumsum(group)[event], np.cumsum(1 - group)[event]   # at risk in each group at every event
    beta = 0.0
    for _ in range(20):
        p = n1 * np.exp(beta) / (n0 + n1 * np.exp(beta))            # chance that the event hits a treated patient
        information = (p * (1 - p)).sum()
        beta += (group[event] - p).sum() / information
    return np.exp(beta + np.array([0, -1.96, 1.96]) / np.sqrt(information))


def true_incidence(g, k, t):
    total = RATES[g].sum()
    return RATES[g, k] / total * (1 - np.exp(-total * t))


# --- compute ------------------------------------------------------------
group, time, cause, censor = simulate()
curves = [incidence(time[group == g], cause[group == g]) for g in (0, 1)]
cause_specific = cox_hazard_ratio(time, cause == 1, group)
# Fine-Gray: patients who died stay "at risk" of relapse until the day they would have been censored
fine_gray = cox_hazard_ratio(np.where(cause == 2, censor, time), cause == 1, group)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 7.5), sharex=True, layout="constrained")
grid = np.linspace(0, HORIZON, 200)
t, (relapse, death), (naive_relapse, naive_death) = curves[0]
top.fill_between(t, 0, relapse, step="post", color="C1", alpha=0.5, label="relapsed first")
top.fill_between(t, relapse, relapse + death, step="post", color="C0", alpha=0.35, label="died first")
top.fill_between(t, relapse + death, 1, step="post", color="0.9", label="event-free")
top.step(t, naive_relapse, where="post", color="C7", lw=2.5, label="naive relapse risk, 1 − KM")
top.plot(grid, true_incidence(0, 0, grid), "k--", lw=1.5, label="true relapse incidence")
top.set(title="control group", ylabel="fraction of patients", ylim=(0, 1))
top.legend(loc="upper left", frameon=True)
for g, (color, name) in enumerate([("C1", "control"), ("C6", "treated")]):
    bottom.step(curves[g][0], curves[g][1][0], where="post", color=color, lw=2.5, label=name)
    bottom.plot(grid, true_incidence(g, 0, grid), "k--", lw=1)
bottom.set(title="relapse incidence in both groups (dashed: truth)", xlabel="years", ylabel="fraction relapsed",
           xlim=(0, HORIZON), ylim=(0, None))
bottom.legend(loc="upper left")


def at_horizon(g, values):
    return values[np.searchsorted(curves[g][0], HORIZON, side="right") - 1]


print(f"control, {HORIZON}-year relapse   truth {true_incidence(0, 0, HORIZON):.1%}, "
      f"Aalen-Johansen {at_horizon(0, relapse):.1%}, naive {at_horizon(0, naive_relapse):.1%}")
print(f"naive relapse + naive death = {at_horizon(0, naive_relapse + naive_death):.1%}")
print(f"treated, {HORIZON}-year relapse   truth {true_incidence(1, 0, HORIZON):.1%}, "
      f"Aalen-Johansen {at_horizon(1, curves[1][1][0]):.1%}")
for name, (hr, low, high) in [("cause-specific", cause_specific), ("Fine-Gray", fine_gray)]:
    print(f"{name + ' hazard ratio':<29}{hr:.2f} ({low:.2f} to {high:.2f})")
plt.show()
