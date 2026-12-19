"""Imitation learning: behaviour cloning and DAgger.

A car learns to follow a winding road from an expert's steering. Copying perfect
driving fails as soon as the car drifts; corrections of its own mistakes fix it.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "bc"           # policy drawn on the road: "bc" (more expert driving) or "dagger"
SHOW_ROUND = 0          # after how many rounds of extra labels (0 to ROUNDS)
FIRST_LABELS = 40       # labels in the first lesson
LABELS_PER_ROUND = 10
GUSTS = 0.25            # gusts while the learner drives
DEMO_GUSTS = 0.02       # gusts while the expert demonstrates
ROUNDS = 8
SEED = 1

HALF_WIDTH, DT = 0.13, 0.05    # road half-width, time step (speed is 1)

# --- the road: a closed curve in equal steps, with its curvature --------
phi = np.linspace(0, 2 * np.pi, 601)
radius = 1 + 0.22 * np.cos(3 * phi) + 0.1 * np.sin(2 * phi)
raw = np.c_[1.35 * radius * np.cos(phi), radius * np.sin(phi)]
along = np.r_[0, np.cumsum(np.hypot(*np.diff(raw, axis=0).T))]
LENGTH, M = along[-1], 600
grid = np.arange(M) * LENGTH / M
road = np.c_[np.interp(grid, along, raw[:, 0]), np.interp(grid, along, raw[:, 1])]
tangent = np.roll(road, -1, 0) - np.roll(road, 1, 0)
angle = np.arctan2(tangent[:, 1], tangent[:, 0])
normal = np.c_[-np.sin(angle), np.cos(angle)]
turn = np.angle(np.exp(1j * (np.roll(angle, -1) - np.roll(angle, 1)))) / (2 * LENGTH / M)
curvature = np.mean([np.roll(turn, k) for k in range(-7, 8)], 0)


def cell(s):
    return (s % LENGTH / LENGTH * M).astype(int) % M


def expert(y, heading, k):
    """Turn with the road and steer back to the centre line."""
    return k + 3 * np.tanh((-12 * y - 4 * heading) / 3)


# --- the learner: ridge regression on 81 local bumps --------------------
BUMP_Y, BUMP_H = np.meshgrid(np.linspace(-0.13, 0.13, 9), np.linspace(-0.9, 0.9, 9))


def features(y, heading, k):
    dy, dh = y[:, None] - BUMP_Y.ravel(), heading[:, None] - BUMP_H.ravel()
    return np.c_[np.exp(-(dy / 0.033)**2 / 2 - (dh / 0.22)**2 / 2), np.ones_like(y), k]


def fit(states):
    """Copy the expert's steering in the given states. Far from them the answer fades to 'no correction'."""
    F, steer = features(*states), expert(*states)
    penalty = np.r_[np.full(82, 0.1), 1e-4]
    w = np.linalg.solve(F.T @ F + np.diag(penalty), F.T @ steer)
    return lambda y, heading, k: features(y, heading, k) @ w


def drive(policy, cars, laps, gusts, rng, same_start=False):
    """Returns the visited states, the tracks, laps driven per car, and who left the road."""
    s = np.zeros(cars) if same_start else rng.uniform(0, LENGTH, cars)
    y, heading, dist, on = np.zeros(cars), np.zeros(cars), np.zeros(cars), np.ones(cars, bool)
    states, track = [], []
    for _ in range(round(laps * LENGTH / DT)):
        k = curvature[cell(s)]
        states.append(np.array([y, heading, k])[:, on])
        track.append([s, y, heading])
        steer = policy(y, heading, k)
        ds = on * np.cos(heading) * DT / (1 - k * y)
        y = y + on * np.sin(heading) * DT
        heading = heading + on * (steer * DT + gusts * np.sqrt(DT) * rng.normal(size=cars)) - k * ds
        s, dist = s + ds, dist + ds
        on &= (np.abs(y) <= HALF_WIDTH) & (np.abs(heading) <= 1.5)
    return np.hstack(states), np.array(track), dist / LENGTH, ~on


def sample(states, m, rng):
    return states[:, rng.integers(states.shape[1], size=m)]


# --- learn --------------------------------------------------------------
rng = np.random.default_rng(SEED)
demos = drive(expert, 6, 1, DEMO_GUSTS, rng)[0]
first = sample(demos, FIRST_LABELS, rng)
data = {"bc": [first], "dagger": [first]}
for i in range(ROUNDS):
    data["bc"].append(np.c_[data["bc"][-1], sample(demos, LABELS_PER_ROUND, rng)])
    learner = fit(data["dagger"][-1])
    visited = drive(learner, 3, 1, GUSTS, rng)[0]                # the learner drives ...
    corrections = sample(visited, LABELS_PER_ROUND, rng)         # ... the expert labels what happened
    data["dagger"].append(np.c_[data["dagger"][-1], corrections])

labels = FIRST_LABELS + LABELS_PER_ROUND * np.arange(ROUNDS + 1)
laps = {m: [drive(fit(d), 24, 2, GUSTS, np.random.default_rng(99))[2].mean() for d in data[m]] for m in data}
expert_laps = drive(expert, 24, 2, GUSTS, np.random.default_rng(99))[2].mean()

# --- draw ---------------------------------------------------------------
shown, policy = data[METHOD][SHOW_ROUND], fit(data[METHOD][SHOW_ROUND])
_, track, _, off = drive(policy, 12, 1, GUSTS, np.random.default_rng(7), same_start=True)
fig, ax = plt.subplot_mosaic([["road", "states"], ["road", "laps"]], figsize=(11, 5.6),
                             width_ratios=[1.25, 1], layout="constrained")
edges = [np.r_[road + side * HALF_WIDTH * normal, (road + side * HALF_WIDTH * normal)[:1]] for side in (-1, 1)]
ax["road"].fill(*np.r_[edges[0], edges[1][::-1]].T, color="0.85")
for c in range(12):
    s, y, _ = track[:, :, c].T
    xy = road[cell(s)] + y[:, None] * normal[cell(s)]
    ax["road"].plot(*xy.T, color="C6", lw=1, alpha=0.8)
    ax["road"].plot(*xy[-1], "x" if off[c] else "o", color="C7" if off[c] else "C6", ms=8, mew=2)
ax["road"].set(aspect="equal", xticks=[], yticks=[],
               title=f"{METHOD}, round {SHOW_ROUND}: {12 - off.sum()} of 12 cars finish the lap (× = left the road)")
ax["road"].grid(False)

gy, gh = np.meshgrid(np.linspace(-HALF_WIDTH, HALF_WIDTH, 80), np.linspace(-1, 1, 80))
flat = gy.ravel(), gh.ravel(), np.zeros(gy.size)
gap = np.abs(policy(*flat) - expert(*flat)).reshape(gy.shape)
ax["states"].pcolormesh(gy, gh, gap, cmap="Greys", vmax=5, vmin=0)
ax["states"].plot(track[:, 1], track[:, 2], color="C6", lw=0.7, alpha=0.6)
ax["states"].plot(*shown[:2, :FIRST_LABELS], "o", ms=4, color="C0", label="first lesson")
ax["states"].plot(*shown[:2, FIRST_LABELS:], "o", ms=4, color="C1", label="extra labels")
ax["states"].set(title="dark: learner steers differently from the expert", xlabel="offset", ylabel="heading error",
                 ylim=(-1, 1))
ax["states"].legend(loc="upper right")
ax["laps"].plot(labels, laps["bc"], "o-", ms=4, label="more expert driving")
ax["laps"].plot(labels, laps["dagger"], "o-", ms=4, label="DAgger")
ax["laps"].axhline(expert_laps, color="k", ls="--", lw=1.2, label="expert")
ax["laps"].set(title="laps until crash (stopped after 2)", xlabel="expert labels used", ylim=(0, 2.1))
ax["laps"].legend(loc="center right")

print(f"expert in the same gusts: {expert_laps:.2f} laps")
print("labels   cloning   DAgger")
for n, a, b in zip(labels, laps["bc"], laps["dagger"]):
    print(f"{n:>6}{a:>10.2f}{b:>9.2f}")
plt.show()
