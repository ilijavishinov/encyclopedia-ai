"""Recurrent events & frailty models.

Simulates subjects with a hidden risk multiplier (frailty) and many events
each, and compares three analyses of the treatment effect.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

# --- knobs (same as on the page) ---------------------------------------
THETA = 1.5        # variance of the frailty (0 = everyone alike)
RATE_RATIO = 0.7   # true effect of the treatment on the event rate
RATE = 1.0         # events per year at average frailty
FOLLOW_UP = 4.0    # maximum follow-up in years
N = 100            # subjects per group
TRIALS = 400       # repeated trials to check how honest the p-values are (0 = skip)
SEED = 8

rng = np.random.default_rng(SEED)
treated = np.repeat([0, 1], N)


def simulate():
    """Given its frailty, each subject has events at a constant rate: a Poisson number at uniform times."""
    frailty = rng.gamma(1 / THETA, THETA, 2 * N) if THETA > 0 else np.ones(2 * N)
    watched = FOLLOW_UP * rng.uniform(0.5, 1, 2 * N)
    counts = rng.poisson(frailty * RATE * np.where(treated, RATE_RATIO, 1) * watched)
    return frailty, watched, [np.sort(rng.uniform(0, w, k)) for w, k in zip(watched, counts)]


def poisson_analysis(counts, watched):
    """Treats all events as independent. Returns the log rate ratio and its standard error."""
    events = np.array([max(counts[treated == g].sum(), 0.5) for g in (0, 1)])
    time = np.array([watched[treated == g].sum() for g in (0, 1)])
    return np.log(events[1] / time[1] / (events[0] / time[0])), np.sqrt((1 / events).sum())


def frailty_analysis(counts, watched):
    """Gamma frailty integrated out: counts are negative binomial. Maximum likelihood over theta and both rates."""
    def rates_given(theta):
        rates = []
        for g in (0, 1):
            n, w = counts[treated == g], watched[treated == g]
            r = max(n.sum(), 0.5) / w.sum()
            for _ in range(25):                              # subjects with a high expectation get less weight
                weight = 1 / (1 + theta * r * w)
                r = max((weight * n).sum() / (weight * w).sum(), 1e-6)
            rates.append(r)
        return np.array(rates)

    def negative_loglik(log_theta):
        a = np.exp(-log_theta)                               # a = 1 / theta
        mu = rates_given(1 / a)[treated] * watched
        return -(gammaln(counts + a) - gammaln(a) + counts * np.log(mu / (a + mu)) - a * np.log1p(mu / a)).sum()

    theta = np.exp(minimize_scalar(negative_loglik, bounds=np.log([1e-3, 12]), method="bounded").x)
    rates = rates_given(theta)
    mu = rates[treated] * watched
    information = [(mu / (1 + theta * mu))[treated == g].sum() for g in (0, 1)]
    return np.log(rates[1] / rates[0]), np.sqrt(1 / information[0] + 1 / information[1]), theta, mu


def first_event_analysis(first, happened):
    """Cox regression that uses only each subject's first event."""
    order = np.argsort(-first)
    group, event = treated[order], happened[order]
    n1, n0 = np.cumsum(group)[event], np.cumsum(1 - group)[event]
    beta = 0.0
    for _ in range(12):
        p = n1 * np.exp(beta) / (n0 + n1 * np.exp(beta))
        information = (p * (1 - p)).sum() + 1e-9              # 1e-9: a tiny trial may have no events at all
        beta = np.clip(beta + (group[event] - p).sum() / information, -4, 4)
    return beta, 1 / np.sqrt(information)


def analyse(watched, events):
    counts = np.array([len(e) for e in events])
    first = np.array([e[0] if len(e) else w for e, w in zip(events, watched)])
    b, se, theta, mu = frailty_analysis(counts, watched)
    results = {"events independent": poisson_analysis(counts, watched), "frailty model": (b, se),
               "first event only": first_event_analysis(first, counts > 0)}
    return results, theta, mu, counts, first


# --- compute ------------------------------------------------------------
frailty, watched, events = simulate()
results, theta, mu, counts, first = analyse(watched, events)
estimated_frailty = (1 / theta + counts) / (1 / theta + mu)   # observed over expected events, pulled toward 1

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["rows", "rows"], ["mean", "first"]], figsize=(9.5, 7.5), height_ratios=[1.3, 1],
                             layout="constrained")
shown = [i for g in (1, 0) for i in sorted(np.flatnonzero(treated == g)[:14], key=lambda i: frailty[i])]
for y, i in enumerate(shown):
    y += y >= 14                                              # gap between the two groups
    ax["rows"].barh(y, watched[i], color=plt.cm.Blues(0.08 + min(0.8, estimated_frailty[i] / 4)), height=0.75)
    ax["rows"].plot(events[i], [y] * len(events[i]), "o", ms=4.5, color="C6" if treated[i] else "C1", mec="white", mew=0.5)
ax["rows"].set(title="28 subjects and their events (darker row: higher estimated frailty)", xlabel="years",
               yticks=[6.5, 21.5], yticklabels=["treated", "control"], xlim=(0, FOLLOW_UP))
for g, (color, name) in enumerate([("C1", "control"), ("C6", "treated")]):
    times = np.sort(np.concatenate([events[i] for i in np.flatnonzero(treated == g)]))
    still_watched = (watched[treated == g] >= times[:, None]).sum(1)
    ax["mean"].step(np.r_[0, times], np.r_[0, np.cumsum(1 / still_watched)], where="post", color=color, lw=2.5, label=name)
    ax["mean"].plot([0, FOLLOW_UP], [0, RATE * (RATE_RATIO if g else 1) * FOLLOW_UP], "k--", lw=1)
ax["mean"].set(title="mean cumulative function (dashed: truth)", xlabel="years", ylabel="events per subject")
ax["mean"].legend()
edges = np.linspace(0, FOLLOW_UP / 2, 9)
f, hit = first[treated == 0], counts[treated == 0] > 0
exposure = np.diff(np.minimum(f[:, None], edges), axis=1).sum(0)
ax["first"].bar(edges[:-1], np.histogram(f[hit], edges)[0] / exposure, np.diff(edges) * 0.92, align="edge",
                color="C1", alpha=0.5, label="observed, control")
t = np.linspace(0, FOLLOW_UP / 2, 100)
ax["first"].plot(t, RATE / (1 + THETA * RATE * t), color="C7", lw=2.5, label="theory with frailty")
ax["first"].axhline(RATE, color="0.4", ls="--", label="average individual's own rate")
ax["first"].set(title="rate of first events", xlabel="years", ylabel="per year", ylim=(0, 1.6 * RATE))
ax["first"].legend()

for name, (b, se) in results.items():
    low, mid, high = np.exp(b + se * np.array([-1.96, 0, 1.96]))
    print(f"{name:<20} ratio {mid:.2f} ({low:.2f} to {high:.2f})")
top = np.sort(counts)[::-1][: round(0.1 * len(counts))].sum() / counts.sum()
print(f"estimated theta {theta:.2f} (truth {THETA});  top 10% of subjects have {top:.0%} of the events")
if TRIALS:
    z = []
    for _ in range(TRIALS):
        _, w, e = simulate()
        z.append([abs(b / se) for b, se in analyse(w, e)[0].values()])
    share = (np.array(z) > 1.96).mean(0)
    print(f"significant in {TRIALS} trials:", ", ".join(f"{name} {s:.0%}" for name, s in zip(results, share)))
plt.show()
