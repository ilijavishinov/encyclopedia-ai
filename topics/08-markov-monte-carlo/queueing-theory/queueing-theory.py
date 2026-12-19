"""Queueing theory: why waiting explodes before a system is full.

Simulates one shared line in front of C servers and compares the mean wait
with the formulas of Erlang and Pollaczek-Khinchine, and with Little's law.
"""
from math import factorial

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LOAD = 0.8              # rho: fraction of time a server is busy (below 1)
SERVERS = 1             # c
SERVICE = "exponential"  # equal, exponential, uneven (mean 1 minute each)
CUSTOMERS = 200_000
SEED = 2

VARIABILITY = {"equal": 0.0, "exponential": 1.0, "uneven": 4.0}   # variance / mean² of the service times
rng = np.random.default_rng(SEED)


def service_times(n):
    if SERVICE == "equal":
        return np.ones(n)
    if SERVICE == "exponential":
        return rng.exponential(1, n)
    p = 0.5 * (1 + np.sqrt(3 / 5))              # most jobs short, a few long: mean 1, variance 4
    short = rng.random(n) < p
    return np.where(short, rng.exponential(1 / (2 * p), n), rng.exponential(1 / (2 * (1 - p)), n))


def mean_wait(load, servers, variability):
    """Erlang C times the variability factor. Exact for one server or exponential service."""
    a = load * servers                           # offered work in units of servers
    all_busy = a**servers / factorial(servers) / (1 - load)
    p_wait = all_busy / (sum(a**k / factorial(k) for k in range(servers)) + all_busy)
    return p_wait / (servers * (1 - load)) * (1 + variability) / 2


# --- simulation: first come, first served ---------------------------------
rate = LOAD * SERVERS                            # arrivals per minute
arrival = np.cumsum(rng.exponential(1 / rate, CUSTOMERS))
service = service_times(CUSTOMERS)
start = np.empty(CUSTOMERS)
free_at = [0.0] * SERVERS                        # when each server becomes free
for i in range(CUSTOMERS):
    s = min(range(SERVERS), key=free_at.__getitem__)   # the server that is free first
    start[i] = max(arrival[i], free_at[s])
    free_at[s] = start[i] + service[i]
departure = start + service

# number in the system: +1 at every arrival, -1 at every departure
times = np.concatenate([arrival, departure])
order = np.argsort(times, kind="stable")
times = times[order]
number = np.cumsum(np.r_[np.ones(CUSTOMERS), -np.ones(CUSTOMERS)][order])
inside = times < arrival[-1]                     # ignore the final emptying
times, number = times[inside], number[inside]
area = np.cumsum(number[:-1] * np.diff(times))   # customer-minutes accumulated so far
L = area[-1] / (times[-1] - times[0])
W = np.mean(departure - arrival)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["trace", "trace"], ["curve", "hist"]], figsize=(9, 7), layout="constrained")
theory_wait = mean_wait(LOAD, SERVERS, VARIABILITY[SERVICE])
theory_number = rate * (theory_wait + 1)
view = times < 240
ax["trace"].step(times[view], number[view], where="post", color="C0", lw=1, label="customers in the system")
running = np.r_[number[0], area / (times[1:] - times[0])]
ax["trace"].plot(times[view], running[view], "C1", lw=2, label="running average")
ax["trace"].axhline(theory_number, color="k", ls="--", lw=1, label="long-run theory")
ax["trace"].set(title="the first four hours", xlabel="minutes", ylabel="customers", xlim=(0, 240),
                ylim=(0, 1.2 * number[view].max()))
ax["trace"].legend(loc="upper left", ncols=3)

loads = np.linspace(0.01, 0.985, 300)
for (name, v), color in zip(VARIABILITY.items(), ["C2", "C0", "C6"]):
    chosen = name == SERVICE
    ax["curve"].plot(loads, [mean_wait(r, SERVERS, v) for r in loads], color=color, lw=3 if chosen else 1.3,
                     label=name)
if SERVERS > 1:
    separate = [mean_wait(r, 1, VARIABILITY[SERVICE]) for r in loads]
    ax["curve"].plot(loads, separate, "--", color="0.5", label="a line per server")
simulated_wait = np.mean(start - arrival)
ax["curve"].plot(LOAD, simulated_wait, "o", color="C1", ms=9, label="simulation")
ax["curve"].set(title="mean wait against load", xlabel="load ρ", ylabel="wait (service times)",
                ylim=(0, 20), xlim=(0, 1))
ax["curve"].legend()

top = int(np.quantile(number, 0.995)) + 1
share = np.bincount(number[:-1].astype(int), weights=np.diff(times), minlength=top + 1)[:top + 1]
share = share / np.diff(times).sum()             # fraction of time with n customers
ax["hist"].bar(range(top + 1), share, color="C0", alpha=0.7, label="simulation")
if SERVERS == 1 and SERVICE == "exponential":
    n = np.arange(top + 1)
    ax["hist"].plot(n, (1 - LOAD) * LOAD**n, "k.-", label="(1 − ρ) ρⁿ")
ax["hist"].set(title="how many are in the system", xlabel="customers n", ylabel="share of time")
ax["hist"].legend()

exact = "exact" if SERVERS == 1 or SERVICE == "exponential" else "approximate"
print(f"arrivals per minute       {rate:.2f}")
print(f"mean wait                 theory {theory_wait:.2f} ({exact}), simulation {simulated_wait:.2f}"
      " service times")
print(f"mean number in system L   theory {theory_number:.2f}, simulation {L:.2f}")
print(f"Little's law, rate x W    {CUSTOMERS / (arrival[-1] - arrival[0]) * W:.2f}")
print(f"99th percentile of the time in system / mean  {np.quantile(departure - arrival, 0.99) / W:.1f}")
plt.show()
