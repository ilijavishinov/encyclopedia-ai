"""Switchback and cluster-randomized experiments: when units interfere.

A discount makes riders request more rides, but drivers are scarce. Compares three ways to
randomize (users, time windows, whole cities) with the true effect of giving it to everyone.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import lfilter

# --- knobs (same as on the page) ---------------------------------------
PRESSURE = 1.5      # requests divided by drivers (0.1 = plenty of drivers, 3 = very crowded)
DISCOUNT = 0.2      # extra requests caused by the discount
WINDOW = 6          # hours between switches (a divisor of 168 works best)
CARRY_OVER = 0.5    # share of the old state that survives one hour (0 to 0.9)
WASHOUT = 0         # hours ignored after each switch
SEED = 1
REPEATS = 300

CITIES, HOURS = 10, 168
WINDOWS = [1, 2, 3, 4, 6, 8, 12, 24, 42, 84]
rng = np.random.default_rng(SEED)
hour = np.arange(HOURS)


def rides(state):
    """Completed rides when a share `state` (0 to 1) of the discount is active; levels off at supply."""
    return 1 - np.exp(-PRESSURE * (1 + DISCOUNT * state))


truth = rides(1) / rides(0) - 1


def carry(assignment, start):
    """The market reacts slowly: state = CARRY_OVER * old state + (1 - CARRY_OVER) * new version."""
    b, a = [1 - CARRY_OVER], [1, -CARRY_OVER]
    return lfilter(b, a, assignment, axis=-1, zi=CARRY_OVER * start[..., None])[0]


def background(count):
    """Log rides without any effect: city level, daily rhythm, slow shocks (weather) and hourly noise."""
    shock = lfilter([np.sqrt(1 - 0.9**2)], [1, -0.9], rng.normal(size=(count, CITIES, HOURS)), axis=-1,
                    zi=0.9 * rng.normal(size=(count, CITIES, 1)))[0]
    return (0.08 * rng.normal(size=(count, CITIES, 1)) + 0.15 * np.sin(2 * np.pi * hour / 24)
            + 0.08 * shock + 0.05 * rng.normal(size=(count, CITIES, HOURS)))


def switchback(count, window):
    coins = rng.random((count, CITIES, int(np.ceil(HOURS / window)))) < 0.5   # one coin per city and window
    on = np.repeat(coins, window, axis=-1)[..., :HOURS].astype(float)
    return on, carry(on, np.full((count, CITIES), 0.5))


def clusters(count):
    half = np.arange(CITIES) < CITIES // 2
    on = np.repeat(rng.permuted(np.tile(half, (count, 1)), axis=1)[..., None], HOURS, axis=-1).astype(float)
    return on, carry(on, on[..., 0])


def estimate(on, state, keep=True):
    """Average log rides in treated hours minus untreated hours, as a percentage change."""
    y = background(len(on)) + np.log(rides(state))
    treated, control = on * keep, (1 - on) * keep
    mean = lambda w: (y * w).sum((1, 2)) / w.sum((1, 2))
    return np.exp(mean(treated) - mean(control)) - 1


# --- compute ------------------------------------------------------------
washout = lambda window: hour % window >= min(WASHOUT, window - 1)
estimates = {
    # riders in the same market share its drivers: scarcity hits both groups alike and cancels out
    "users": (1 + DISCOUNT) * np.exp(rng.normal(0, 0.008, REPEATS)) - 1,
    "switchback": estimate(*switchback(REPEATS, WINDOW), washout(WINDOW)),
    "cities": estimate(*clusters(REPEATS)),
}
curve = []
for window in WINDOWS:
    e = estimate(*switchback(REPEATS, window), washout(window))
    curve.append((abs(e.mean() - truth), e.std(), np.sqrt(np.mean((e - truth) ** 2))))
bias, noise, total = np.array(curve).T

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["sw", "cl"], ["hist", "hist"], ["curve", "curve"]], figsize=(9, 8.5),
                             height_ratios=[1, 1.1, 1], layout="constrained")
off_on = LinearSegmentedColormap.from_list("off-on", ["C1", "C0"])
for key, (_, state), title in [("sw", switchback(1, WINDOW), f"switchback: flips every {WINDOW} h"),
                               ("cl", clusters(1), "clusters: whole cities")]:
    ax[key].imshow(state[0], aspect="auto", cmap=off_on, vmin=0, vmax=1, interpolation="nearest")
    ax[key].hlines(np.arange(CITIES - 1) + 0.5, -0.5, HOURS - 0.5, color="white", lw=2)
    ax[key].set(title=f"{title} (blue: discount)", xlabel="hour of the week", ylabel="city", yticks=[],
                xticks=range(0, HOURS, 24))
    ax[key].grid(False)

everything = np.concatenate([[0], *estimates.values()])
edges = np.linspace(everything.min(), everything.max(), 90)
for row, ((name, e), color) in enumerate(zip(estimates.items(), ["C7", "C0", "C6"])):
    counts = np.histogram(e, edges)[0]
    ax["hist"].bar(edges[:-1], 0.8 * counts / counts.max(), np.diff(edges), bottom=2 - row,
                   align="edge", color=color, alpha=0.6)
    ax["hist"].plot([e.mean()] * 2, [2 - row, 2.88 - row], "k", lw=2)
ax["hist"].axvline(truth, color="C2", ls="--", lw=2.2, label="true effect on total rides")
ax["hist"].set_yticks([2.4, 1.4, 0.4], estimates)
ax["hist"].set(title=f"estimates in {REPEATS} repeated experiments (black: average)")
ax["hist"].xaxis.set_major_formatter("{x:.0%}")
ax["hist"].legend(loc="upper center", bbox_to_anchor=(0.62, 1))

where = np.arange(len(WINDOWS))
ax["curve"].plot(where, bias, "C3", lw=2, label="bias from carry-over")
ax["curve"].plot(where, noise, "C4", lw=2, label="noise (SD)")
ax["curve"].plot(where, total, "k", lw=2.5, label="total error (RMSE)")
ax["curve"].set_xticks(where, WINDOWS)
ax["curve"].set(title="switchback: choosing the window", xlabel="window length (hours)", ylim=(0, None))
ax["curve"].yaxis.set_major_formatter("{x:.0%}")
ax["curve"].legend(loc="upper center")

print(f"true effect on total rides    {truth:.1%}")
for name, e in estimates.items():
    print(f"{name:<12} mean ± SD        {e.mean():.1%} ± {e.std():.1%}")
kept = np.arange(1, WINDOW + 1) > min(WASHOUT, WINDOW - 1)
theory = 1 - np.mean(CARRY_OVER ** np.arange(1, WINDOW + 1)[kept])
print(f"switchback shrinkage (theory) {theory:.2f}  ->  {truth * theory:.1%}")
print(f"best window                   {WINDOWS[np.argmin(total)]} h   (error {total.min():.1%})")
plt.show()
