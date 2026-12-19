"""Model deployment: batch, cache or online, and how many users should test a new version.

Old predictions are wrong predictions. Exact formulas give the share of wrong decisions and the cost
of each way to serve a model; a simulation of many users checks them. Then: a canary release.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MODE = "batch"            # batch, cache, online
PERIOD = 24.0             # T: hours between batch runs, or how long the cache keeps an answer
VISITS_PER_DAY = 2.0
MEMORY = 50.0             # tau: hours until a user's state has only 37% correlation with the past
CANARY_SHARE = 0.10       # share of the traffic that gets the new version
EXTRA_ERRORS = 0.02       # the new version is broken: so many more errors
SEED = 2

COST_BATCH, COST_ONLINE = 1, 4    # per prediction
PIPELINE = 2                      # hours until a batch result is available
REQUESTS_PER_HOUR, USUAL_ERROR, RESULT_DELAY, SURE = 10_000, 0.05, 3, 4
RATE = VISITS_PER_DAY / 24


def wrong(age):
    """Share of wrong yes/no decisions when the prediction is `age` hours old."""
    return np.arccos(np.exp(-np.asarray(age, float) / MEMORY)) / np.pi


def average_wrong(start, length):
    """Mean of wrong(age) for ages spread evenly over [start, start + length]."""
    u = np.linspace(np.sqrt(start), np.sqrt(start + length), 400)   # age = u**2 tames the steep start
    return np.trapezoid(2 * u * wrong(u**2), u) / length


def quality(mode, period):
    """(share of wrong decisions, cost per request, share of predictions that nobody uses)"""
    if mode == "online":
        return 0.0, COST_ONLINE, 0.0
    if mode == "batch":
        return average_wrong(PIPELINE, period), COST_BATCH / (RATE * period), np.exp(-RATE * period)
    later_visits = RATE * period         # visits per cycle that get a stored answer; the first one is fresh
    return later_visits * average_wrong(0, period) / (1 + later_visits), COST_ONLINE / (1 + later_visits), 0.0


def simulate_user(rng, hours=96, dt=0.1):
    """Hidden state of one user, the visits, and the (possibly old) value each visit gets."""
    steps = int(hours / dt) + 1
    keep = np.exp(-dt / MEMORY)
    state = np.empty(steps)
    state[0] = rng.normal()
    for i, noise in enumerate(rng.normal(size=steps - 1), 1):
        state[i] = keep * state[i - 1] + np.sqrt(1 - keep**2) * noise
    visits = np.sort(rng.uniform(0, hours, rng.poisson(RATE * hours)))
    made, last = [], -np.inf
    for t in visits:
        if MODE == "batch":
            last = max(0, np.floor((t - PIPELINE) / PERIOD) * PERIOD)
        elif MODE == "online" or t - last > PERIOD:
            last = t
        made.append(last)
    served = state[np.round(np.array(made) / dt).astype(int)] if len(visits) else np.array([])
    return np.arange(steps) * dt, state, visits, served


def wrong_visits(t, state, visits, served):
    return (served > 0) != (np.interp(visits, t, state) > 0)


# --- compute ------------------------------------------------------------
error, cost, unused = quality(MODE, PERIOD)
rng = np.random.default_rng(SEED)
check = np.concatenate([wrong_visits(*simulate_user(rng)) for _ in range(1500)])

needed = SURE**2 * USUAL_ERROR * (1 - USUAL_ERROR) / EXTRA_ERRORS**2     # requests until we are sure


def bad_answers(share):
    return EXTRA_ERRORS * (needed + share * REQUESTS_PER_HOUR * RESULT_DELAY)


# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(8.5, 9), layout="constrained", height_ratios=[1, 1.2, 0.9])
t, state, visits, served = simulate_user(np.random.default_rng(SEED))
bad = wrong_visits(t, state, visits, served)
top.plot(t, state, color="0.5", lw=1, label="true state")
top.vlines(visits, np.interp(visits, t, state), served, color="0.6", lw=1)
top.plot(visits[~bad], served[~bad], "o", color="C0", label="visit, right side of the line")
top.plot(visits[bad], served[bad], "o", color="C7", label="visit, wrong decision")
top.axhline(0, color="k", ls="--", lw=1)
top.set(title=f"one user, {MODE}", xlabel="hour", ylabel="state")
top.legend(ncols=3, loc="upper center")
top.margins(y=0.25)

periods = np.geomspace(0.5, 180, 60)
for mode, color in [("batch", "C0"), ("cache", "C2")]:
    curve = np.array([quality(mode, p)[:2] for p in periods])
    middle.plot(curve[:, 1], curve[:, 0], color=color, label=f"{mode}, T from 0.5 hours to 7.5 days")
middle.plot(COST_ONLINE, 0, "o", color="C6", label="online")
middle.plot(cost, error, "o", ms=11, mfc="none", mec="k", mew=2, label="your choice")
middle.set(xscale="log", xlabel="cost per request (log scale)", ylabel="wrong decisions", title="lower left is better")
middle.legend()

shares = np.geomspace(0.001, 1, 100)
bottom.loglog(shares, bad_answers(shares), color="C1")
bottom.plot(CANARY_SHARE, bad_answers(CANARY_SHARE), "o", color="C1")
bottom.axhline(EXTRA_ERRORS * needed, color="0.5", ls="--", label="unavoidable")
bottom.set(xlabel="share of traffic on the new version", ylabel="bad answers", title="a broken version, until it is stopped")
bottom.legend()

print(f"{MODE}, T = {PERIOD:g} h, {VISITS_PER_DAY:g} visits per day")
print(f"wrong decisions       {error:.1%}   (1,500 simulated users: {check.mean():.1%})")
print(f"cost per request      {cost:.2f}")
print(f"never used            {unused:.0%}")
print(f"canary with {CANARY_SHARE:.1%}:    stopped after {needed / (CANARY_SHARE * REQUESTS_PER_HOUR) + RESULT_DELAY:.1f} h, "
      f"{bad_answers(CANARY_SHARE):.0f} bad answers")
plt.show()
