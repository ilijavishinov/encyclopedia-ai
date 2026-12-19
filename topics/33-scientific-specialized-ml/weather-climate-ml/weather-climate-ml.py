"""A learned weather model for Lorenz's toy atmosphere.

One least-squares fit learns the change over six hours from five neighbouring points.
Applying it again and again gives a forecast; chaos decides how long it is worth anything.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TRAINING_DAYS = 20
DEGREE = 3                # 1 = neighbours added up, 2 = plus their products, 3 = plus products of three
START_ERROR = 0.3         # how badly the starting state is known (the climate has a spread of 3.6)
MEMBERS = 1               # ensemble members; try 12
SEED = 1
RING, FORCE, DT, SUB, LEAD, CASES = 40, 8, 0.01, 5, 40, 8   # 4 steps of six hours = one day


def derivative(x):
    return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + FORCE


def six_hours(x):
    """Runge-Kutta, five substeps: the 'true physics' of this world."""
    for _ in range(SUB):
        a = derivative(x)
        b = derivative(x + DT / 2 * a)
        c = derivative(x + DT / 2 * b)
        d = derivative(x + DT * c)
        x = x + DT / 6 * (a + 2 * b + 2 * c + d)
    return x


def features(x):
    """For every point of the ring: its five neighbours and, if allowed, their products."""
    s = np.stack([np.roll(x, k, axis=-1) for k in (2, 1, 0, -1, -2)], -1)
    out = [np.ones(s.shape[:-1])[..., None], s]
    if DEGREE > 1:
        out.append((s[..., :, None] * s[..., None, :])[..., *np.triu_indices(5)])
    if DEGREE > 2:
        three = s[..., :, None, None] * s[..., None, :, None] * s[..., None, None, :]
        i, j, k = np.array([(a, b, c) for a in range(5) for b in range(a, 5) for c in range(b, 5)]).T
        out.append(three[..., i, j, k])
    return np.concatenate(out, -1)


def fit(states):
    """Ridge regression on the change in six hours, the same weights at every point of the ring."""
    F = features(states[:-1]).reshape(-1, features(states[:1]).shape[-1])
    target = (states[1:] - states[:-1]).ravel()
    scale = np.sqrt((F**2).mean(0))                     # without this the matrix is too ill-conditioned
    scale[scale == 0] = 1
    F = F / scale
    w = np.linalg.solve(F.T @ F + 1e-8 * len(F) * np.eye(F.shape[1]), F.T @ target) / scale
    return lambda x: np.clip(x + features(x) @ w, -40, 40)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
x = np.full(RING, FORCE) + rng.normal(0, 0.01, RING)
for _ in range(400):                                    # let the weather settle
    x = six_hours(x)
states = [x := six_hours(x) for _ in range(TRAINING_DAYS * 4 + 1)]
model = fit(np.array(states))
one_step = np.sqrt(np.mean([((model(s) - n)**2).mean() for s, n in zip(states[:100], states[1:101])]))

error = {name: np.zeros(LEAD + 1) for name in ("learned", "true equations", "no change", "ensemble mean", "spread")}
for case in range(CASES):
    for _ in range(60):
        x = six_hours(x)
    start = x + rng.normal(0, START_ERROR, RING)
    members = np.r_[start[None], x + rng.normal(0, START_ERROR, (MEMBERS - 1, RING))]
    truth, learned, physics = x.copy(), start.copy(), start.copy()
    if case == 0:
        picture = [[x.copy()], [start.copy()]]             # the first forecast is drawn
    for k in range(1, LEAD + 1):
        truth, learned, physics, members = six_hours(truth), model(learned), six_hours(physics), model(members)
        for name, guess in [("learned", learned), ("true equations", physics), ("no change", x),
                            ("ensemble mean", members.mean(0))]:
            error[name][k] += np.sqrt(((guess - truth)**2).mean()) / CASES
        error["spread"][k] += np.sqrt(members.var(0).mean()) / CASES
        if case == 0:
            picture[0].append(truth.copy())
            picture[1].append(learned.copy())

climate, y = [], states[-1]
for _ in range(600):                                    # left running: is the long-run climate still right?
    y = model(y)
    climate.append(y)
truth_climate = [x := six_hours(x) for _ in range(600)]
days = np.arange(LEAD + 1) / 4
useful = {n: f"{days[np.argmax(error[n] > 3.6)]:.2f}" if (error[n] > 3.6).any() else "over 10"
          for n in ("learned", "true equations")}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["truth", "forecast", "error"], ["truth", "forecast", "climate"]],
                             figsize=(11, 5), width_ratios=[1, 1, 1.6], layout="constrained")
for key, data, title in [("truth", picture[0], "true weather"), ("forecast", picture[1], "learned forecast")]:
    ax[key].imshow(np.array(data), cmap="PuOr_r", vmin=-8, vmax=12, origin="lower", aspect="auto",
                   extent=(0, RING, 0, LEAD / 4), interpolation="nearest")
    ax[key].set(title=title, xlabel="place on the ring", ylabel="days ahead")
    ax[key].grid(False)
for name, style in [("learned", "C0-"), ("true equations", "C2-"), ("no change", "C1-")]:
    ax["error"].plot(days, error[name], style, label=name)
if MEMBERS > 1:
    ax["error"].plot(days, error["ensemble mean"], "C4-", label="ensemble mean")
    ax["error"].plot(days, error["spread"], "C4--", label="spread of the ensemble")
ax["error"].axhline(3.6 * np.sqrt(2), color="0.6", ls=":")
ax["error"].set(title=f"average of {CASES} forecasts", xlabel="days ahead", ylabel="error (RMSE)")
ax["error"].legend(fontsize=8)
bins = np.arange(-10, 18, 1)
ax["climate"].hist(np.ravel(truth_climate), bins, density=True, color="C2", alpha=0.6, label="true model")
ax["climate"].hist(np.ravel(climate), bins, density=True, histtype="step", color="C0", lw=2, label="learned, left running")
ax["climate"].set(title="climate after 150 days", xlabel="value at a point")
ax["climate"].legend(fontsize=8)

print(f"error of one six-hour step: {one_step:.3f}")
for name in ("learned", "true equations", "no change"):
    print(f"{name:15s} error after 5 days: {error[name][20]:.2f}")
if MEMBERS > 1:
    print(f"ensemble mean   error after 5 days: {error['ensemble mean'][20]:.2f}, spread {error['spread'][20]:.2f}")
print("useful (error below 3.6) up to: " + ", ".join(f"{n} {d} days" for n, d in useful.items()))
blew_up = np.abs(climate[-1]).max() > 34
print("long run: " + ("blew up" if blew_up else f"stable, mean {np.mean(climate):.2f} (truth {np.mean(truth_climate):.2f})"))
plt.show()
