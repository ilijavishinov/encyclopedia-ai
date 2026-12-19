"""Value iteration & policy iteration on Jack's car rental.

Computes the optimal nightly car moves exactly from the known probabilities,
and compares how much work value, policy and modified policy iteration need.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import poisson

# --- knobs (same as on the page) ---------------------------------------
K = np.inf            # evaluation sweeps per improvement: 1 = value iteration, np.inf = policy iteration
GAMMA = 0.9           # discount
MOVE_COST = 2.0       # cost of moving one car
CUSTOMERS_A = 3.0     # mean customers per day at branch A
TOLERANCE = 0.01      # stop when the largest error in V is below this
STATE = (17, 4)       # cars at A and B in the action-value plot

CARS, MOVES = 20, np.arange(-5, 6)     # cars per branch at most; moves A -> B


def branch(customers, returns):
    """P[n, m]: chance of m cars tonight given n this morning. income[n]: expected rental income."""
    P, income = np.zeros((CARS + 1, CARS + 1)), np.zeros(CARS + 1)
    for n in range(CARS + 1):
        rented = poisson.pmf(np.arange(n + 1), customers)
        rented[n] = poisson.sf(n - 1, customers)            # everyone beyond n finds no car
        income[n] = 10 * rented @ np.arange(n + 1)
        for q in range(n + 1):
            room = CARS - (n - q)
            back = poisson.pmf(np.arange(room + 1), returns)
            back[room] = poisson.sf(room - 1, returns)      # a full branch sends extra cars away
            P[n, n - q:] += rented[q] * back
    return P, income


P_a, income_a = branch(CUSTOMERS_A, 3)
P_b, income_b = branch(4, 2)
A, B = np.meshgrid(np.arange(CARS + 1), np.arange(CARS + 1), indexing="ij")   # all 441 states


def q_value(V, move):
    """Value of `move` in every state: pay, earn tomorrow's rents, continue with V."""
    a, b = np.clip(A - move, 0, CARS), np.clip(B + move, 0, CARS)
    expected_next = P_a @ V @ P_b.T
    q = -MOVE_COST * abs(move) + income_a[a] + income_b[b] + GAMMA * expected_next[a, b]
    return np.where((move <= A) & (-move <= B), q, -np.inf)


def improve(V):
    """Greedy policy for V. The maximum is also the first evaluation sweep with it."""
    q = np.array([q_value(V, m) for m in MOVES])
    return MOVES[q.argmax(0)], q.max(0)


def solve(k, V_star=None, tolerance=1e-7):
    V, policy, work, rounds = np.zeros(A.shape), np.zeros(A.shape, int), 0, 0
    curve, policies = [], []             # (work, largest error) after every sweep
    while True:
        old_V, old_policy = V, policy
        policy, V = improve(V)
        work, rounds = work + len(MOVES), rounds + 1
        change, sweep = abs(V - old_V).max(), 1
        policies.append(policy)
        curve.append((work, np.nan if V_star is None else abs(V - V_star).max()))
        while sweep < k and change > 1e-3 * (1 - GAMMA):
            new_V = q_value(V, policy)   # the same backup, but only for the chosen action
            change, V = abs(new_V - V).max(), new_V
            work, sweep = work + 1, sweep + 1
            curve.append((work, np.nan if V_star is None else abs(V - V_star).max()))
        if V_star is None:
            done = change < tolerance
        else:
            done = curve[-1][1] < tolerance and (k < np.inf or (policy == old_policy).all())
        if done:
            return V, policies, rounds, np.array(curve)


# --- compute ------------------------------------------------------------
V_star, policies, *_ = solve(20)
best = policies[-1]
runs = {"value iteration (k = 1)": solve(1, V_star, TOLERANCE),
        "policy iteration (k = ∞)": solve(np.inf, V_star, TOLERANCE),
        "modified, k = 20": solve(20, V_star, TOLERANCE)}
V, policies, rounds, curve = solve(K, V_star, TOLERANCE)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["policy", "value"], ["error", "actions"]], figsize=(9.5, 8),
                             height_ratios=[1.25, 1], layout="constrained")
for key, M, style, title in [("policy", policies[-1], dict(cmap="RdBu_r", vmin=-6.5, vmax=6.5),
                              f"cars moved A → B, after {rounds} iterations"), ("value", V, {}, "value of each evening")]:
    image = ax[key].imshow(M, origin="lower", **style)
    ax[key].set(title=title, xlabel="cars at B", ylabel="cars at A")
    ax[key].plot(STATE[1], STATE[0], "ks", mfc="none", ms=10)
    ax[key].grid(False)
    fig.colorbar(image, ax=ax[key], shrink=0.8)
for (name, run), color in zip(runs.items(), ["C1", "C0", "C2"]):
    ax["error"].semilogy(*run[3].T, color=color, label=name)
ax["error"].axhline(TOLERANCE, color="0.6", ls="--", lw=1)
ax["error"].set(title="largest error in V", xlabel="work (1 unit = one action in every state)")
ax["error"].legend()
q = np.array([q_value(V, m)[STATE] for m in MOVES])
ax["actions"].bar(MOVES, np.where(np.isfinite(q), q - q.max(), np.nan))
ax["actions"].set(title=f"what each move loses with {STATE[0]} cars at A, {STATE[1]} at B", xlabel="cars moved A → B",
                  xticks=MOVES)

print(f"optimal values       from {V_star.min():.1f} to {V_star.max():.1f}")
print(f"{'method':<26}{'iterations':>11}{'work':>7}{'policy optimal at':>19}")
for name, (_, plans, n, c) in runs.items():
    first = next((i for i, p in enumerate(plans, 1) if (p == best).all()), None)
    print(f"{name:<26}{n:>11}{int(c[-1, 0]):>7}{first!s:>19}")
print(f"no-move states       {(best == 0).sum()} of {best.size}")
plt.show()
