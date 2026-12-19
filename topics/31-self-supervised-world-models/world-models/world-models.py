"""World model: learn the physics of a pendulum, then plan inside the learned model.

The motor is too weak to lift the pendulum directly. The agent collects data, fits
a model of the dynamics, imagines many torque sequences in it and executes the
first torque of the best one. After every episode it refits the model.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MODEL = "rbf"          # rbf (48 local bumps + torque), linear (in angle, speed and torque)
HORIZON = 25           # planning horizon in steps of 0.05 s, 5 to 40
CANDIDATES = 96        # imagined torque sequences per step, in 3 rounds, 24 to 240
EPISODES = 8           # episode 0 uses random torques
SEED = 5

DT, GRAVITY, FRICTION, MAX_TORQUE = 0.05, 10, 0.1, 3
STEPS, BLOCK = 200, 5  # steps per episode; a torque is held for 5 steps
angle_centres = -np.pi + np.arange(8) * 2 * np.pi / 8
speed_centres = np.linspace(-8, 8, 6)
rng = np.random.default_rng(SEED)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def true_acceleration(angle, speed, torque):
    return -GRAVITY * np.sin(angle) - FRICTION * speed + torque


def features(angle, speed, torque):
    if MODEL == "linear":
        bumps = np.stack([angle, speed], axis=1)
    else:      # a grid of bumps over angle and speed
        a = np.exp(-wrap(angle[:, None] - angle_centres)**2 / (2 * 0.45**2))
        b = np.exp(-(speed[:, None] - speed_centres)**2 / (2 * 1.6**2))
        bumps = (a[:, :, None] * b[:, None, :]).reshape(len(angle), -1)
    return np.c_[bumps, torque, np.ones(len(angle))]


def fit(data):
    """Ridge regression: predict the acceleration that followed each (angle, speed, torque)."""
    angle, speed, torque, acceleration = np.array(data).T
    F = features(angle, speed, torque)
    return np.linalg.solve(F.T @ F + 0.1 * np.eye(F.shape[1]), F.T @ acceleration)


def rollout(state, torques, acceleration):
    """Follow many torque sequences (one per row) from the same state. Returns all angles and speeds."""
    angle, speed = [np.full(len(torques), float(s)) for s in state]
    path = [(angle, speed)]
    for torque in torques.T:
        speed = speed + DT * acceleration(angle, speed, torque)
        angle = wrap(angle + DT * speed)
        path.append((angle, speed))
    return np.array(path).transpose(1, 2, 0)           # (angle / speed, sequence, time)


def plan(state, previous):
    """Cross-entropy method, inside the model: sample, keep the best 15%, sample around them; 3 rounds."""
    blocks = -(-HORIZON // BLOCK)
    mean, std = np.zeros(blocks), np.full(blocks, float(MAX_TORQUE))
    if previous is not None:                           # start from the previous plan, shifted by one step
        mean = previous[np.minimum(np.arange(blocks) * BLOCK + 1, HORIZON - 1)]
        std = np.full(blocks, 0.6 * MAX_TORQUE)
    n = -(-CANDIDATES // 3)
    best, best_reward = None, -np.inf
    for _ in range(3):
        torque = (mean + std * rng.normal(size=(n, blocks))).clip(-MAX_TORQUE, MAX_TORQUE)
        sequences = np.repeat(torque, BLOCK, axis=1)[:, :HORIZON]
        angle, _ = rollout(state, sequences, learned_acceleration)
        reward = -np.cos(angle[:, 1:]).sum(1)          # height of the bob, summed over the imagined future
        order = np.argsort(-reward)
        if reward[order[0]] > best_reward:
            best, best_reward = sequences[order[0]], reward[order[0]]
        elite = torque[order[:max(2, round(0.15 * n))]]
        mean, std = elite.mean(0), elite.std(0).clip(0.2)
    return best


def learned_acceleration(angle, speed, torque):
    return features(angle, speed, torque) @ weights


# --- act, learn, repeat -------------------------------------------------
data, upright, log = [], [], []
for episode in range(EPISODES):
    state, torques, path, dreams, misses = (0.0, 0.0), None, [(0.0, 0.0)], [], []      # start hanging down
    for t in range(STEPS):
        if episode > 0:
            torques = plan(state, torques)
            dream, real = [rollout(state, torques[None], physics)[:, 0]
                           for physics in (learned_acceleration, true_acceleration)]
            misses.append(np.hypot(wrap(dream[0, -1] - real[0, -1]), dream[1, -1] - real[1, -1]))
            if t % 40 == 20:
                dreams.append((dream, real))
        elif t % BLOCK == 0:
            torques = rng.uniform(-MAX_TORQUE, MAX_TORQUE, 1)
        acceleration = true_acceleration(*state, torques[0])
        data.append((*state, torques[0], acceleration))
        speed = state[1] + DT * acceleration
        state = (wrap(state[0] + DT * speed), speed)
        path.append(state)
    path = np.array(path).T
    upright.append(DT * (-np.cos(path[0, 1:]) > 0.9).sum())
    log.append({"path": path, "dreams": dreams, "weights": weights if episode else None,
                "data": len(data) - STEPS, "miss": np.mean(misses) if episode else np.nan})
    weights = fit(data)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["first", "last"], ["height", "bars"]], figsize=(10, 8.2),
                             height_ratios=[1.5, 1], layout="constrained")
x, y = np.meshgrid(np.linspace(-np.pi, np.pi, 120), np.linspace(-9, 9, 120))


def draw_path(axis, angle, speed, *style, **options):
    jump = np.r_[False, abs(np.diff(angle)) > np.pi]            # do not connect -pi with +pi
    axis.plot(np.where(jump, np.nan, angle), speed, *style, **options)


for key, episode in [("first", 1), ("last", EPISODES - 1)]:
    run = log[episode]
    weights = run["weights"]
    learned = learned_acceleration(x.ravel(), y.ravel(), np.zeros(x.size)).reshape(x.shape)
    image = ax[key].imshow(abs(learned - true_acceleration(x, y, 0)), vmin=0, vmax=8, origin="lower",
                           extent=(-np.pi, np.pi, -9, 9), aspect="auto")
    ax[key].plot(*np.array(data[:run["data"]])[:, :2].T, ".", ms=2, color="0.45", label="data so far")
    draw_path(ax[key], *run["path"], "C3", lw=1.6, label="this episode")
    for i, (dream, real) in enumerate(run["dreams"]):
        draw_path(ax[key], *real, "C2", lw=2, label=None if i else "same torques, real physics")
        draw_path(ax[key], *dream, "C1--", lw=2, label=None if i else "imagined plan")
    ax[key].set(title=f"episode {episode}: planning with the model so far", xlabel="angle (0 = hanging down)",
                ylabel="angular speed", ylim=(-9, 9), xticks=[-np.pi, 0, np.pi],
                xticklabels=["-π", "0", "π"])
    ax[key].grid(False)
handles, labels = ax["last"].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside upper center", ncols=4)
fig.colorbar(image, ax=ax["last"], label="error of the model's acceleration")
for episode, color in [(0, "0.6"), (1, "C1"), (EPISODES - 1, "C0")]:
    height = -np.cos(log[episode]["path"][0])
    ax["height"].plot(np.arange(STEPS + 1) * DT, height, color=color, label=f"episode {episode}")
ax["height"].set(title="height of the bob (1 = upright)", xlabel="seconds", ylim=(-1.1, 1.6))
ax["height"].legend(ncols=3, loc="upper center")
ax["bars"].bar(range(EPISODES), upright, 0.7, color=["0.7"] + ["C0"] * (EPISODES - 1))
ax["bars"].set(title="seconds upright, of 10 (episode 0: random torques)", xlabel="episode", ylim=(0, 10))

print(f"model {MODEL}, horizon {HORIZON * DT:.2f} s, {CANDIDATES} imagined sequences per step")
print("episode   seconds upright   dream vs reality after the horizon")
for episode, run in enumerate(log):
    miss = f"{run['miss']:.2f}" if episode else "-"
    print(f"{episode:>7}   {upright[episode]:15.2f}   {miss:>34}")
plt.show()
