"""Reward shaping & reward hacking.

A runner on a small course gets bonuses on the way to the finish. Computes what a
perfect learner does for every size of the bonus, and how fast Q-learning learns.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EXTRA = "closer"       # none, closer, potential, targets
BONUS = 0.15           # size of the bonus b
PATIENCE = 0.95        # discount factor gamma
SEED = 11
RUNS, EPISODES, MAX_STEPS, MAX_BONUS = 20, 80, 60, 0.3

COURSE = ["...T.........", "....T........", "S....##.....G", ".....##......", "............."]
ROWS, COLS, n = len(COURSE), len(COURSE[0]), len(COURSE) * len(COURSE[0])
kind = np.array([c for row in COURSE for c in row])
START, FINISH = [int(np.flatnonzero(kind == c)[0]) for c in "SG"]


def neighbour(s, dr, dc):
    r, c = s // COLS + dr, s % COLS + dc
    inside = 0 <= r < ROWS and 0 <= c < COLS and COURSE[r][c] != "#"
    return r * COLS + c if inside else s


NEXT = np.array([[neighbour(s, *m) for m in [(-1, 0), (0, 1), (1, 0), (0, -1)]] for s in range(n)])
distance, queue = np.full(n, 99), [FINISH]
distance[FINISH] = 0
for s in queue:
    for t in NEXT[s]:
        if distance[t] == 99 and kind[t] != "#":
            distance[t] = distance[s] + 1
            queue.append(t)
distance[kind == "#"] = 0
runnable = (kind != "#") & (np.arange(n) != FINISH)


def rewards(extra, b):
    """Reward for every state and move: 1 at the finish plus the bonus."""
    here, there = np.arange(n)[:, None], NEXT
    if extra == "closer":            # pays for a step closer, charges nothing for a step back
        bonus = b * (distance[there] < distance[here])
    elif extra == "potential":       # gamma * height(new) - height(old); height is 0 once it is over
        height = np.where(np.arange(n) == FINISH, 0, b * (distance.max() + 1 - distance))
        bonus = PATIENCE * height[there] - height[here]
    elif extra == "targets":
        bonus = b * ((kind[there] == "T") & (there != here))
    else:
        bonus = np.zeros(NEXT.shape)
    return bonus + (there == FINISH), bonus


def perfect_learner(extra, b, steps=40):
    """Value iteration on the shaped reward, then follow the best policy."""
    r, bonus = rewards(extra, b)
    V = np.zeros(n)
    for _ in range(3000):
        new = np.where(runnable, (r + PATIENCE * V[NEXT]).max(1), 0)
        done = np.abs(new - V).max() < 1e-7
        V = new
        if done:
            break
    path, true_reward = [START], 0.0
    while len(path) <= steps and path[-1] != FINISH:
        s = path[-1]
        q = r[s] + PATIENCE * V[NEXT[s]]
        path.append(int(NEXT[s, np.argmax(q > q.max() - 1e-5)]))
        true_reward += (path[-1] == FINISH) * PATIENCE ** (len(path) - 2)
    return V[START], path, true_reward


def honest_reward(extra, b):
    """Shaped reward of the best runner who never steps back."""
    r, _ = rewards(extra, b)
    V = np.zeros(n)
    for s in sorted(np.flatnonzero(runnable), key=lambda s: distance[s]):
        V[s] = max(r[s, a] + PATIENCE * V[t] for a, t in enumerate(NEXT[s]) if distance[t] < distance[s])
    return V[START]


def q_learning(extra, b, rng):
    """Share of runs that reach the finish, for every episode. All runs are simulated side by side."""
    r, _ = rewards(extra, b)
    Q, run, finished = np.zeros((RUNS, n, 4)), np.arange(RUNS), []
    for _ in range(EPISODES):
        s = np.full(RUNS, START)
        for _ in range(MAX_STEPS):
            greedy = (Q[run, s] + 1e-7 * rng.random((RUNS, 4))).argmax(1)
            a = np.where(rng.random(RUNS) < 0.1, rng.integers(4, size=RUNS), greedy)
            t, active = NEXT[s, a], s != FINISH
            target = r[s, a] + PATIENCE * Q[run, t].max(1) * (t != FINISH)
            Q[run, s, a] += 0.5 * active * (target - Q[run, s, a])
            s = np.where(active, t, s)
        finished.append(np.mean(s == FINISH))
    return np.array(finished)


# --- compute ------------------------------------------------------------
sizes = np.linspace(0, MAX_BONUS, 61)
sweep = [perfect_learner(EXTRA, b) for b in sizes]
best, true = np.array([v[0] for v in sweep]), np.array([v[2] for v in sweep])
honest = np.array([honest_reward(EXTRA, b) for b in sizes])
_, path, true_now = perfect_learner(EXTRA, BONUS)
curves = {e: q_learning(e, BONUS, np.random.default_rng(SEED)) for e in ["none", "closer", "potential", "targets"]}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["course", "course"], ["sweep", "learning"]], figsize=(10.5, 7), layout="constrained")
picture = np.where(kind == "#", np.nan, -distance.astype(float)).reshape(ROWS, COLS)
ax["course"].imshow(picture, cmap=plt.get_cmap("Blues").with_extremes(bad="0.5"), vmin=-distance.max(), vmax=12)
wobble = np.arange(len(path)) * 2.4
ax["course"].plot(np.array(path) % COLS + 0.07 * np.sin(wobble), np.array(path) // COLS + 0.07 * np.cos(wobble), "k", lw=1.6)
ax["course"].plot(path[-1] % COLS, path[-1] // COLS, "o", color="C1", ms=13)
for s in np.flatnonzero(kind == "T") if EXTRA == "targets" else []:
    ax["course"].plot(s % COLS, s // COLS, "o", mfc="none", mec="C4", ms=22, mew=5)
for s, label in [(START, "start"), (FINISH, "finish")]:
    ax["course"].text(s % COLS, s // COLS + 0.38, label, ha="center", va="center", weight="bold")
ax["course"].grid(False)
ax["course"].set(xticks=[], yticks=[], title=f"extra reward: {EXTRA}, b = {BONUS}: the perfect learner "
                 + (f"finishes in {len(path) - 1} steps" if path[-1] == FINISH else "never finishes"))
ax["sweep"].plot(sizes, best, color="C7", lw=2.2, label="shaped reward, best behaviour")
ax["sweep"].plot(sizes, honest, color="C0", ls="--", lw=2.2, label="shaped reward, straight to the finish")
ax["sweep"].fill_between(sizes, honest, best, color="C7", alpha=0.2)
ax["sweep"].plot(sizes, true, color="C2", lw=2.6, label="true reward of the best behaviour")
ax["sweep"].axvline(BONUS, color="k", ls=":")
ax["sweep"].set(title="perfect learner, for every bonus", xlabel="bonus b")
ax["sweep"].legend()
for (name, curve), color in zip(curves.items(), ["C6", "C1", "C2", "C4"]):
    smooth = [curve[max(0, i - 2):i + 3].mean() for i in range(EPISODES)]
    ax["learning"].plot(np.arange(1, EPISODES + 1), smooth, color=color, lw=3 if name == EXTRA else 1.6, label=name)
ax["learning"].set(title=f"Q-learning: share of {RUNS} runs that finish", xlabel="episode", ylim=(-0.02, 1.03))
ax["learning"].legend(loc="upper center")

cheats = sizes[true == 0]
print(f"perfect learner           {'finishes' if path[-1] == FINISH else 'never finishes'}, true reward {true_now:.2f}")
print(f"cheating pays from b =    {f'{cheats[0]:.3f}' if len(cheats) else f'never (up to {MAX_BONUS})'}")
print("Q-learning finishes in    episodes 6-15   last 10")
for name, curve in curves.items():
    print(f"  {name:<24}{curve[5:15].mean():>10.0%}{curve[-10:].mean():>12.0%}")
plt.show()
