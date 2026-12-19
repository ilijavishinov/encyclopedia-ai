"""Inverse RL: inferring the reward.

Watches simulated walkers in one town, recovers how much they dislike grass, mud
and water (maximum entropy inverse RL), and uses these costs to plan in a new town.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ROUTES = 20                      # routes watched
CAREFULNESS = 3.0                # high = walkers nearly always take the cheapest route
TRUE_COST = [1.0, 2.0, 4.0, 6.0] # hidden cost per step: road, grass, mud, water
STEPS = 26                       # learning steps
SEED = 1

TOWN_A = [".ww..mm.", ".wwg.mm.", ".wwg.mm.", ".wwggmmm", "...ggmm.", ".....mm.", ".ww..gg.", ".ww..gw."]
TOWN_B = ["........", "........", "..wwww..", ".....mww", "mgg..mww", ".gg.gmww", ".gmmmmww", ".gg.gg.."]
N, HORIZON = 8, 40
NAMES, COLORS = ["road", "grass", "mud", "water"], ["0.7", "C2", "C3", "C0"]
STARTS, GOAL_A, START_B, GOAL_B = [0, 24, 56, 59], 7, 0, 63


def ground(town):
    return np.array([".gmw".index(c) for row in town for c in row])


def neighbour(s, dr, dc):
    r, c = s // N + dr, s % N + dc
    return r * N + c if 0 <= r < N and 0 <= c < N else s


NEXT = np.array([[neighbour(s, dr, dc) for dr, dc in [(-1, 0), (0, 1), (1, 0), (0, -1)]] for s in range(N * N)])


def soft_policy(town, theta, goal):
    """Value iteration with a soft maximum: good moves are likely, bad ones rare."""
    V, policies = np.full(N * N, -1000.0), []
    V[goal] = 0
    for _ in range(HORIZON):
        Q = theta[town][NEXT] + V[NEXT]
        top = Q.max(1, keepdims=True)
        V = top[:, 0] + np.log(np.exp(Q - top).sum(1))
        policies.append(np.exp(Q - V[:, None]))
        V[goal] = 0
    return policies[::-1], V


def walk(policies, start, goal, rng):
    route = [start]
    for p in policies:
        if route[-1] == goal:
            break
        route.append(NEXT[route[-1], rng.choice(4, p=p[route[-1]])])
    return route


def expected_ground(town, theta, goal, start_prob):
    """How many steps on each kind of ground would somebody with these weights take? And the log-likelihood part."""
    policies, V = soft_policy(town, theta, goal)
    here, used = start_prob.copy(), np.zeros(4)
    for p in policies:
        moving = np.where(np.arange(N * N) == goal, 0, here)
        arrived = np.bincount(NEXT.ravel(), (moving[:, None] * p).ravel(), N * N)
        used += np.bincount(town, arrived, 4)
        arrived[goal] += here[goal]
        here = arrived
    return used, start_prob @ V


def cheapest_route(town, cost, start, goal):
    V = np.full(N * N, 1e6)
    V[goal] = 0
    for _ in range(100):
        V = np.minimum(V, (cost[town][NEXT] + V[NEXT]).min(1))
    route = [start]
    while route[-1] != goal:
        s = route[-1]
        route.append(NEXT[s, np.argmin(cost[town][NEXT[s]] + V[NEXT[s]])])
    return route


# --- watch the walkers in town A ----------------------------------------
rng = np.random.default_rng(SEED)
true_cost, town_a, town_b = np.array(TRUE_COST), ground(TOWN_A), ground(TOWN_B)
policies, _ = soft_policy(town_a, -CAREFULNESS * true_cost, GOAL_A)
routes = [walk(policies, STARTS[i % 4], GOAL_A, rng) for i in range(ROUTES)]
people = np.mean([np.bincount(town_a[r[1:]], minlength=4) for r in routes], 0)
start_prob = np.bincount([r[0] for r in routes], minlength=N * N) / ROUTES

# --- learn the weights: make the model use the same ground as the people -
theta = np.full(4, -1.0)
history = [theta]
for _ in range(STEPS):
    model, logZ = expected_ground(town_a, theta, GOAL_A, start_prob)
    likelihood = theta @ people - logZ
    nudged = [expected_ground(town_a, theta + 0.02 * e, GOAL_A, start_prob)[0] for e in np.eye(4)]
    curvature = (np.array(nudged) - model) / 0.02
    direction = np.linalg.solve((curvature + curvature.T) / 2 + 1e-3 * np.eye(4), people - model)
    size = min(1, 1.5 / max(np.abs(direction).max(), 1e-9))
    for _ in range(6):                            # halve the step if it would make things worse
        new = np.minimum(theta + size * direction, 0)
        if new @ people - expected_ground(town_a, new, GOAL_A, start_prob)[1] >= likelihood - 1e-9:
            break
        size /= 2
    theta = new
    history.append(theta)
relative = np.array(history) / np.minimum(np.array(history)[:, :1], -0.02)

# --- plan in town B -----------------------------------------------------
plans = {"learned costs": cheapest_route(town_b, np.maximum(-theta, 0.02), START_B, GOAL_B),
         "true costs": cheapest_route(town_b, true_cost, START_B, GOAL_B),
         "shortest": cheapest_route(town_b, np.ones(4), START_B, GOAL_B)}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(12, 4.2), width_ratios=[1, 1, 1.3], layout="constrained")
for a, town, goal, title in [(ax[0], town_a, GOAL_A, f"town A: {ROUTES} watched routes"),
                             (ax[1], town_b, GOAL_B, "town B: planned routes")]:
    for k in range(1, 4):
        cells = np.flatnonzero(town == k)
        a.scatter(cells % N, cells // N, marker="s", s=430, color=COLORS[k], alpha=0.4, lw=0)
    a.text(goal % N, goal // N, "goal", ha="center", va="center", weight="bold", zorder=5,
           bbox={"color": "w", "pad": 1.5})
    a.set(title=title, xlim=(-0.6, 7.6), ylim=(7.6, -0.6), aspect="equal", xticks=[], yticks=[])
    a.grid(False)
for r in routes:
    shift = rng.uniform(-0.3, 0.3)
    ax[0].plot(np.array(r) % N + shift, np.array(r) // N + shift, color="C6", lw=1.2, alpha=0.5)
for (name, r), style, shift in zip(plans.items(), ["C6-", "k--", "C7-"], [0, 0.12, -0.12]):
    ax[1].plot(np.array(r) % N + shift, np.array(r) // N + shift, style, lw=2.2, label=name)
ax[1].legend(loc="lower left", frameon=True, fontsize=7.5)
for k in range(1, 4):
    ax[2].plot(np.minimum(relative[:, k], 15), color=COLORS[k], lw=2.2, label=NAMES[k])
    ax[2].axhline(true_cost[k] / true_cost[0], color=COLORS[k], ls="--", lw=1.2)
ax[2].set(title="learned cost relative to road (dashed: truth)", xlabel="learning step", ylim=(0, 12))
ax[2].legend(loc="upper left")

print("steps per trip on     " + "".join(f"{n:>8}" for n in NAMES))
print("  people              " + "".join(f"{v:>8.2f}" for v in people))
model = expected_ground(town_a, theta, GOAL_A, start_prob)[0]
print("  model after learning" + "".join(f"{v:>8.2f}" for v in model))
print("true cost / road      " + "".join(f"{v:>8.1f}" for v in true_cost / true_cost[0]))
print("learned cost / road   " + "".join(f"{v:>8.1f}" for v in relative[-1]))
for name, r in plans.items():
    print(f"town B, {name:<14}true cost {true_cost[town_b[r[1:]]].sum():.1f}")
plt.show()
