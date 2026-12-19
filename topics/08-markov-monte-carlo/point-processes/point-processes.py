"""Poisson and Hawkes processes: random events in time.

Simulates events with a constant rate, a daily rhythm or self-excitation,
and checks the gaps and the counts against a Poisson process.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import poisson

# --- knobs (same as on the page) ---------------------------------------
BASE_RATE = 1.0       # mu, spontaneous events per hour
RHYTHM = 0.0          # 0 to 1: strength of the daily rhythm (try 0.8)
BRANCHING = 0.6       # eta, children per event, below 1 (the page starts at 0: plain Poisson)
FADING = 1.0          # beta, how fast the excitement fades, per hour
WINDOW = 6            # hours per counting window
HOURS = 6000          # length of the simulation
SEED = 4


def base_rate(t):
    """Rate of spontaneous events; the rhythm peaks at 15:00."""
    return BASE_RATE * (1 + RHYTHM * np.sin(2 * np.pi * (t - 9) / 24))


def simulate(rng):
    """Spontaneous events by thinning, then generation after generation of children."""
    top = BASE_RATE * (1 + RHYTHM)                              # a rate that is always high enough
    t = rng.uniform(0, HOURS, rng.poisson(top * HOURS))
    t = t[rng.random(len(t)) * top < base_rate(t)]              # keep each with probability rate / top
    generations = [t]
    while len(t):
        children = rng.poisson(BRANCHING, len(t))               # how many each event triggers
        t = np.repeat(t, children) + rng.exponential(1 / FADING, children.sum())
        t = t[t < HOURS]
        generations.append(t)
    times = np.concatenate(generations)
    triggered = np.arange(len(times)) >= len(generations[0])
    order = np.argsort(times)
    return times[order], triggered[order]


def intensity(grid, times):
    """Base rate plus a fading bump for every earlier event."""
    age = grid[:, None] - times[None, :]
    bumps = np.where(age > 0, np.exp(-FADING * np.maximum(age, 0)), 0).sum(axis=1)
    return base_rate(grid) + BRANCHING * FADING * bumps


def fano_theory():
    """Variance / mean of the counts per window, exact for a constant base rate."""
    if RHYTHM > 0:
        return None
    decay, limit = FADING * (1 - BRANCHING), 1 / (1 - BRANCHING)**2
    return limit + (1 - limit) * (1 - np.exp(-decay * WINDOW)) / (decay * WINDOW)


# --- compute ------------------------------------------------------------
times, triggered = simulate(np.random.default_rng(SEED))
gaps = np.diff(times)
counts = np.histogram(times, bins=np.arange(0, HOURS + 1e-9, WINDOW))[0]
rate = len(times) / HOURS
start = 240.0                                  # show two days after the start-up phase
near = times[(times > start - 60) & (times < start + 48)]
grid = np.linspace(start, start + 48, 3000)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["time", "time"], ["gaps", "counts"]], figsize=(9, 6.5), layout="constrained")
level = intensity(grid, near)
ax["time"].fill_between(grid - start, level, color="C6", alpha=0.16)
ax["time"].plot(grid - start, level, color="C6", label="intensity λ(t)")
ax["time"].axhline(rate, color="k", ls="--", lw=1, label="long-run rate")
visible = (times > start) & (times < start + 48)
depth = level.max()
for kind, color, name in [(~triggered, "C0", "spontaneous event"), (triggered, "C1", "triggered event")]:
    ax["time"].vlines(times[visible & kind] - start, -0.2 * depth, -0.05 * depth, color=color, label=name)
ax["time"].set(title="two days of events", xlabel="hours", ylabel="events per hour", xlim=(0, 48))
ax["time"].legend(loc="upper right", ncols=4)

longest = 5 / rate
ax["gaps"].hist(gaps, bins=np.linspace(0, longest, 26), density=True, color="C2", alpha=0.75,
                label="simulated")
s = np.linspace(0, longest, 200)
ax["gaps"].plot(s, rate * np.exp(-rate * s), "k", label="Poisson process, same rate")
ax["gaps"].set(title="time between events", xlabel="gap (hours)", ylabel="density")
ax["gaps"].legend()
k = np.arange(int(np.quantile(counts, 0.995)) + 3)
ax["counts"].bar(k, [np.mean(counts == i) for i in k], color="C2", alpha=0.75, label="simulated")
ax["counts"].plot(k, poisson.pmf(k, counts.mean()), "k", label="Poisson process, same rate")
ax["counts"].set(title=f"events per {WINDOW} hours", xlabel="count", ylabel="share of windows")
ax["counts"].legend()

print(f"events                 {len(times):,}")
print(f"mean rate              {rate:.2f}   theory mu / (1 - eta) = {BASE_RATE / (1 - BRANCHING):.2f}")
print(f"triggered events       {triggered.mean():.1%}")
theory = fano_theory()
note = f"   theory {theory:.2f}" if theory else ""
print(f"Fano factor            {counts.var() / counts.mean():.2f}{note}")
plt.show()
