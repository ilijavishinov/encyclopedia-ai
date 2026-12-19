"""Poisson process: events that happen at random moments.

Simulates arrivals at a constant average rate. Counting them in equal windows
gives a Poisson distribution, timing the gaps gives an exponential one.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln

# --- knobs (same as on the page) ---------------------------------------
RATE = 2.0        # lambda: average number of events per unit of time, 0.2 to 10
WINDOW = 1.0      # t: length of the windows in which events are counted, 0.5 to 5
DURATION = 560.0  # simulated time (the page starts with 60, its button adds 500)
SEED = 1


def poisson_pmf(k, mean):
    """mean^k e^(-mean) / k!, computed through logarithms so large k cannot overflow."""
    return np.exp(k * np.log(mean) - mean - gammaln(k + 1))


# --- compute ------------------------------------------------------------
# The gaps between events are exponential, so arrival times are their running sum.
# Draw more than enough gaps, then keep the events before DURATION.
rng = np.random.default_rng(SEED)
expected = RATE * DURATION
gaps = rng.exponential(1 / RATE, int(expected + 10 * np.sqrt(expected) + 20))
arrivals = np.cumsum(gaps)
arrivals = arrivals[arrivals < DURATION]
gaps = np.diff(arrivals)

windows = int(DURATION // WINDOW)                  # only complete windows count
which = (arrivals // WINDOW).astype(int)           # the window each event falls in
counts = np.bincount(which[which < windows], minlength=windows)

mean = RATE * WINDOW
k = np.arange(int(np.ceil(mean + 4 * np.sqrt(mean) + 3)) + 1)
frequency = np.array([(counts == i).mean() for i in k])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["times", "times"], ["counts", "gaps"]], figsize=(9, 6.5),
                             height_ratios=[1, 2.6], layout="constrained")
view = max(10 * WINDOW, 10)                        # show the first windows only
shown = arrivals[arrivals < view]
ax["times"].vlines(shown, 0.15, 0.85, color="C0", lw=2)
for w in range(min(windows, round(view / WINDOW))):
    if w % 2 == 0:
        ax["times"].axvspan(w * WINDOW, (w + 1) * WINDOW, color="C2", alpha=0.12, lw=0)
    ax["times"].text((w + 0.5) * WINDOW, 1.04, counts[w], ha="center", fontsize=9, color="0.3")
ax["times"].set(xlabel="time", xlim=(0, view), ylim=(0, 1), yticks=[])
ax["times"].set_title("arrival times; above each window: its number of events", pad=18)
ax["times"].grid(False)

ax["counts"].bar(k, frequency, 0.96, color="C0", alpha=0.8, label=f"{windows} simulated windows")
ax["counts"].plot(k, poisson_pmf(k, mean), "ko", ms=5, label=f"Poisson(λt = {mean:g})")
ax["counts"].set(title="events per window", xlabel="k", ylabel="share of windows")
ax["counts"].xaxis.get_major_locator().set_params(integer=True)
ax["counts"].legend()

longest = 5 / RATE
heights, edges = np.histogram(gaps, 30, (0, longest))
width = edges[1]
tau = np.linspace(0, longest, 300)
ax["gaps"].bar(edges[:-1], heights / (len(gaps) * width), width, align="edge", color="C1", alpha=0.8,
               label=f"{len(gaps)} simulated gaps")
ax["gaps"].plot(tau, RATE * np.exp(-RATE * tau), "k--", label=f"Exponential(λ = {RATE:g})")
ax["gaps"].set(title="time between two events", xlabel="gap τ", ylabel="density", xlim=(0, longest))
ax["gaps"].legend()

# memoryless: having already waited 1/lambda does not shorten the remaining wait
wait = 1 / RATE
waited = gaps[gaps > wait]
print(f"events              {len(arrivals)} in {DURATION:g} time units")
print(f"count per window    mean {counts.mean():.2f}, variance {counts.var(ddof=1):.2f}   (theory: both {mean:.2f})")
print(f"mean gap            {gaps.mean():.3f}   (theory 1/lambda = {1 / RATE:.3f})")
print(f"memoryless check    P(gap > {wait:.3g}) = {(gaps > wait).mean():.3f}")
print(f"                    P(gap > {2 * wait:.3g} | gap > {wait:.3g}) = {(waited > 2 * wait).mean():.3f}"
      f"   (theory: both {np.exp(-1):.3f})")
plt.show()
