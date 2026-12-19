"""Change-point detection.

Finds the moments at which a noisy series changes: offline with PELT (best cuts
of the whole record) and online with CUSUM or Bayesian run lengths (live alarms).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATA = "mean"        # mean (it jumps 4 times), variance (only the spread changes), none, drift
SIZE = 2.0           # size of the changes in noise standard deviations
COST = "mean"        # offline: each segment has its own mean, or its own "mean+variance"
PENALTY = 2.0        # offline: price of one cut, times ln(n)
ONLINE = "cusum"     # cusum, bayes
THRESHOLD = 6.0      # CUSUM alarm level
RUN_LENGTH = 100     # Bayes: expected number of steps between changes
SEED = 2

N, TRUE_CUTS = 300, [70, 130, 190, 240]
rng = np.random.default_rng(SEED)
noise, segment = rng.normal(size=N), np.searchsorted(TRUE_CUTS, np.arange(N), side="right")
y = {"mean": SIZE * np.array([0, 1, -0.3, 0.9, 0.1])[segment] + noise,
     "variance": noise * np.where(segment % 2, 1 + SIZE, 1),
     "none": noise,
     "drift": SIZE * 1.5 * np.arange(N) / N + noise}[DATA]
cuts_exist = DATA in ("mean", "variance")


def pelt(y, penalty):
    """Exact best segmentation. best[t] = lowest cost of the first t points, including penalties."""
    sums, squares = np.r_[0, np.cumsum(y)], np.r_[0, np.cumsum(y**2)]
    shortest = 1 if COST == "mean" else 4

    def segment_cost(start, end):           # squared error around the segment's own mean
        n = end - start
        error = np.maximum(squares[end] - squares[start] - (sums[end] - sums[start]) ** 2 / n, 1e-9)
        return error if COST == "mean" else n * (np.log(np.maximum(error / n, 0.02)) + 1)

    best, previous = np.full(len(y) + 1, np.inf), np.zeros(len(y) + 1, int)
    best[0] = -penalty
    starts, checked = np.array([0]), 0
    for t in range(1, len(y) + 1):
        allowed = t - starts >= shortest
        total = best[starts] + segment_cost(starts, t)
        checked += len(starts)
        if allowed.any():
            winner = np.argmin(np.where(allowed, total, np.inf))
            best[t], previous[t] = total[winner] + penalty, starts[winner]
        starts = np.r_[starts[~allowed | (total <= best[t])], t]   # a start that loses now never wins later
    cuts, t = [], previous[len(y)]
    while t > 0:
        cuts.insert(0, int(t))
        t = previous[t]
    return cuts, checked


def cusum(y, threshold, allowance=0.5, learn=12):
    """Evidence for "too high" and "too low". After an alarm the normal level is learned again."""
    up, down, alarms, start = np.zeros(len(y)), np.zeros(len(y)), [], 0
    for t in range(len(y)):
        if t - start < learn:
            normal = y[start:t + 1].mean()
            continue
        before = t > start + learn          # right after learning there is no evidence yet
        up[t] = max(0, (up[t - 1] if before else 0) + y[t] - normal - allowance)
        down[t] = max(0, (down[t - 1] if before else 0) - y[t] + normal - allowance)
        if max(up[t], down[t]) > threshold:
            alarms.append(t)
            start = t + 1
    return up, down, alarms


def bayes_run_length(y, expected_run):
    """Probability of every run length (steps since the last change) after each observation."""
    hazard, table = 1 / expected_run, np.zeros((len(y), len(y) + 1))
    p, mean, precision = np.ones(1), np.zeros(1), np.full(1, 1 / 9)     # prior: level ~ N(0, 3²)
    for t, value in enumerate(y):
        variance = 1 + 1 / precision        # how well does each run length predict the new value?
        p = p * np.exp(-(value - mean) ** 2 / (2 * variance)) / np.sqrt(2 * np.pi * variance)
        p = np.r_[hazard * p.sum(), (1 - hazard) * p]                   # change now, or the run goes on
        p /= p.sum()
        mean = np.r_[0, (mean * precision + value) / (precision + 1)]
        precision = np.r_[1 / 9, precision + 1]
        table[t, :len(p)] = p
    return table


# --- compute ------------------------------------------------------------
cuts, checked = pelt(y, PENALTY * np.log(N))
if ONLINE == "cusum":
    up, down, alarms = cusum(y, THRESHOLD)
else:
    table = bayes_run_length(y, RUN_LENGTH)
    likely = table.argmax(axis=1)
    alarms = [t for t in range(1, N) if likely[t] < likely[t - 1] - 3]

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, layout="constrained")
for a in (top, bottom):
    for cut in TRUE_CUTS if cuts_exist else []:
        a.axvline(cut, ls="--", color="0.4", lw=1.2)
top.plot(y, "C0.", ms=4)
for start, end in zip([0, *cuts], [*cuts, N]):
    centre, sd = y[start:end].mean(), y[start:end].std()
    top.plot([start, end], [centre, centre], "C1", lw=3)
    if COST != "mean":
        top.fill_between([start, end], centre - 2 * sd, centre + 2 * sd, color="C1", alpha=0.2)
for cut in cuts:
    top.axvline(cut, color="C1", lw=1.3)
top.set_title(f"offline: {len(cuts)} cuts found with PELT (dashed: true changes)")
if ONLINE == "cusum":
    bottom.fill_between(range(N), up, color="C2", alpha=0.5, label="evidence for “too high”")
    bottom.fill_between(range(N), -down, color="C6", alpha=0.5, label="evidence for “too low”")
    for sign in (-1, 1):
        bottom.axhline(sign * THRESHOLD, ls="--", color="C7", lw=1.3)
    bottom.plot(alarms, [THRESHOLD if up[t] > THRESHOLD else -THRESHOLD for t in alarms], "C7o", ms=7, label="alarm")
else:
    bottom.imshow(np.log10(np.maximum(table[:, :130].T, 1e-4)), origin="lower", aspect="auto", extent=(0, N, 0, 130))
    bottom.plot(likely, "C1", lw=2, label="most likely run length")
    bottom.plot(alarms, np.full(len(alarms), 2), "C7o", ms=7, label="change announced")
    bottom.grid(False)
bottom.set(title=f"online: {ONLINE}", xlabel="time")
bottom.legend(loc="lower left")

print(f"offline cuts       {cuts if len(cuts) <= 12 else f'{len(cuts)} cuts'}   true: {TRUE_CUTS if cuts_exist else 'none'}")
print(f"segments checked   {checked} of {N * (N + 1) // 2}")
print(f"online alarms      {alarms}")
if cuts_exist:
    first = [next((a for a in alarms if cut <= a < end), None) for cut, end in zip(TRUE_CUTS, [*TRUE_CUTS[1:], N])]
    delays = [a - cut for a, cut in zip(first, TRUE_CUTS) if a is not None]
    print(f"changes noticed    {len(delays)} of {len(TRUE_CUTS)}, false alarms {len(alarms) - len(delays)}"
          + (f", average delay {np.mean(delays):.1f} steps" if delays else ""))
plt.show()
