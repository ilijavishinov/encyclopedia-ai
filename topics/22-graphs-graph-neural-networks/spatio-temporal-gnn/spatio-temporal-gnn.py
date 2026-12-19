"""Spatio-temporal graph models: forecasting traffic with the sensors ahead.

Simulates jams that move backwards through a small road network and fits one
linear forecast per horizon from the past of the sensor and its neighbours.
The learned weights show where the jam comes from.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
HOPS = 6             # how many stations the model may look ahead and behind, 0 to 6
WAVE = 0.6           # speed of the jam wave, stations per 5 minutes
DIRECTED = True      # False: the graph only knows the distance, not ahead or behind
HORIZON = 6          # marked horizon in steps of 5 minutes
SEED = 3

SENSORS, LAGS, STEPS_AHEAD, STEPS, KMH = 26, 6, 12, 1500, 70
# two motorways (10-17 and 18-25) merge into one road (9 ... 0) that leads to the city
AHEAD = np.zeros((SENSORS, SENSORS))                 # AHEAD[v, u] = 1: u is the next station for a driver at v
for v in range(1, SENSORS):
    AHEAD[v, 9 if v in (10, 18) else v - 1] = 1
BEHIND = AHEAD.T / np.maximum(AHEAD.sum(0), 1)[:, None]


def simulate(rng):
    """Congestion from 0 (free) to 1 (standstill): it persists, and it moves against the traffic."""
    x, jam, out = np.zeros(SENSORS), np.zeros(SENSORS), []
    for _ in range(STEPS + 100):
        new_jam = rng.uniform(size=SENSORS) < 0.012
        jam = np.where(new_jam, rng.uniform(0.5, 1, SENSORS), 0.75 * jam)
        x = np.clip(0.93 * ((1 - WAVE) * x + WAVE * AHEAD @ x) + 0.5 * jam, 0, 1)
        out.append(x)
    return np.array(out[100:]) + rng.normal(0, 0.03, (STEPS, SENSORS))


def stations(hops):
    """One matrix per distance: 'go k stations ahead' (k > 0) or 'behind' (k < 0, average over branches)."""
    P = {k: np.linalg.matrix_power(AHEAD if k >= 0 else BEHIND, abs(k)) for k in range(-hops, hops + 1)}
    if not DIRECTED:
        P = {k: (P[k] + P[-k]) / 2 for k in range(hops + 1)}
    return P


def features(x, hops):
    """Rows: every sensor at every time. Columns: each distance at each of the last LAGS steps, and a constant."""
    t = np.arange(LAGS - 1, STEPS - STEPS_AHEAD)
    columns = [(x @ P.T)[t - lag].ravel() for P in stations(hops).values() for lag in range(LAGS)]
    return np.stack(columns + [np.ones(len(t) * SENSORS)], 1)


def targets(x):
    t = np.arange(LAGS - 1, STEPS - STEPS_AHEAD)
    return np.stack([x[t + h].ravel() for h in range(1, STEPS_AHEAD + 1)], 1)


def fit(x, hops):
    """Ridge regression. One column of weights per forecast horizon, shared by all sensors."""
    F = features(x, hops)
    return np.linalg.solve(F.T @ F + np.eye(F.shape[1]), F.T @ targets(x))


rng = np.random.default_rng(SEED)
train, test = simulate(rng), simulate(rng)
truth = targets(test)
weights = {"road network": fit(train, HOPS), "own history only": fit(train, 0)}
forecast = {"road network": features(test, HOPS) @ weights["road network"],
            "own history only": features(test, 0) @ weights["own history only"],
            "last value": np.repeat(test[LAGS - 1:STEPS - STEPS_AHEAD].reshape(-1, 1), STEPS_AHEAD, 1)}
error = {name: KMH * np.sqrt(np.mean((f - truth) ** 2, 0)) for name, f in forecast.items()}
newest = weights["road network"][:-1].reshape(-1, LAGS, STEPS_AHEAD)[:, 0].T      # (horizon, distance)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["road", "road"], ["example", "example"], ["error", "weights"]], figsize=(9, 9),
                             height_ratios=[0.8, 1, 1.2], layout="constrained")
colors = {"road network": "C0", "own history only": "C1", "last value": "C3"}
main = np.arange(10)                                  # space-time diagram of the main road
image = ax["road"].imshow(100 - KMH * test[200:320, main].T, aspect="auto", origin="lower", cmap="Reds_r",
                          extent=(0, 600, -0.5, 9.5))
ax["road"].set(title="speed on the main road: jams start somewhere and creep away from the city",
               xlabel="minutes", ylabel="station")
ax["road"].grid(False)
fig.colorbar(image, ax=ax["road"], label="km/h")

gain = np.sum((forecast["own history only"] - truth) ** 2 - (forecast["road network"] - truth) ** 2, 1)
row = gain.argmax()                                   # the moment where the neighbours help most
t, v = LAGS - 1 + row // SENSORS, row % SENSORS
past = np.arange(-min(t, 24), 1)
ax["example"].plot(5 * past, 100 - KMH * test[t + past, v], "k", label="measured")
minutes = 5 * np.arange(1, STEPS_AHEAD + 1)
ax["example"].plot(np.r_[0, minutes], 100 - KMH * np.r_[test[t, v], truth[row]], "k:", label="what really happened")
for name in ("road network", "own history only"):
    ax["example"].plot(minutes, 100 - KMH * forecast[name][row], color=colors[name], lw=2.5, label=name)
ax["example"].set(title=f"the example where the neighbours help most (station {v})",
                  xlabel="minutes from now", ylabel="km/h")
ax["example"].legend(loc="lower left")

for name, e in error.items():
    ax["error"].plot(minutes, e, "o-", ms=4, color=colors[name], label=name)
ax["error"].axvline(5 * HORIZON, color="0.6", lw=1)
ax["error"].set(title="typical error", xlabel="minutes ahead", ylabel="km/h", ylim=(0, None))
ax["error"].legend()
distance = list(stations(HOPS))
size = abs(newest).max()
ax["weights"].imshow(newest, cmap="RdBu_r", vmin=-size, vmax=size, aspect="auto", origin="lower",
                     extent=(distance[0] - 0.5, distance[-1] + 0.5, 2.5, 62.5))
reach = min(60, 5 * (HOPS + 0.5) / WAVE)
ax["weights"].plot([0, WAVE * reach / 5], [0, reach], "k--", label="how far the wave travels")
ax["weights"].set(title="weight of the newest value", xlabel="stations ahead (negative: behind)",
                  ylabel="minutes ahead", ylim=(2.5, 62.5))
ax["weights"].grid(False)
ax["weights"].legend(loc="upper left")

print(f"{'typical error, km/h':<20}" + "".join(f"{m:>7} min" for m in (5, 15, 30, 60)))
for name, e in error.items():
    print(f"{name:<20}" + "".join(f"{e[m // 5 - 1]:>11.1f}" for m in (5, 15, 30, 60)))
print(f"largest weight at {5 * HORIZON} minutes: {distance[newest[HORIZON - 1].argmax()]} stations ahead "
      f"(the wave travels {WAVE * HORIZON:.1f})")
plt.show()
