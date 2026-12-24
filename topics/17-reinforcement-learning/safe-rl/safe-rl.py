"""Safe RL: a constrained MDP solved with a Lagrange multiplier (plain, PI-controlled, or a fixed penalty).

A 5x8 gridworld: reward 1 at the goal, cost 1 per step on a hazard, 20% sideways slips. Each iteration evaluates
the policy exactly, moves soft action values toward Q_r - lambda * Q_c and updates lambda by dual ascent.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---
BUDGET = 0.2        # cost budget d, 0 .. 0.5
METHOD = "lag"      # "lag" (dual ascent), "pi" (PI-Lagrangian), "fixed" (fixed penalty)
ETA = 10.0          # multiplier learning rate, 0.5 .. 20
KP = 10.0           # proportional gain (PI only), 0 .. 30
LAM_FIXED = 1.0     # fixed penalty, 0 .. 5
MAP = ["........", "........", "........", ".HHHHHH.", "S......G"]
GAMMA, SLIP, TAU, KAP, ITERS = 0.95, 0.2, 0.01, 0.1, 300

NR, NC = len(MAP), len(MAP[0])
NS, START, GOAL = NR * NC, 4 * NC + 0, 4 * NC + 7
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]                        # up right down left
haz = np.array([MAP[s // NC][s % NC] == "H" for s in range(NS)], float)
P = np.zeros((NS, 4, NS))
for s in range(NS):
    if s == GOAL:
        continue                                                 # the goal ends the episode
    r, c = divmod(s, NC)
    for a in range(4):
        for b, p in [(a, 1 - SLIP), ((a + 1) % 4, SLIP / 2), ((a + 3) % 4, SLIP / 2)]:
            r2, c2 = r + MOVES[b][0], c + MOVES[b][1]
            if not (0 <= r2 < NR and 0 <= c2 < NC):
                r2, c2 = r, c                                    # walls keep you in place
            P[s, a, r2 * NC + c2] += p
RSA, CSA = P[:, :, GOAL], P @ haz                                # expected reward and cost of each (state, action)


def softmax(q):
    e = np.exp((q - q.max(1, keepdims=True)) / TAU)
    return e / e.sum(1, keepdims=True)


def evaluate(pi):
    """Exact policy evaluation: solve (I - gamma P_pi) V = r_pi, for reward and for cost."""
    M = np.eye(NS) - GAMMA * np.einsum("sa,sat->st", pi, P)
    return np.linalg.solve(M, (pi * RSA).sum(1)), np.linalg.solve(M, (pi * CSA).sum(1))


q = np.zeros((NS, 4))
lam = LAM_FIXED if METHOD == "fixed" else 0.0
integ, hist = 0.0, []
for it in range(ITERS + 1):
    pi = softmax(q)
    vr, vc = evaluate(pi)
    hist.append((vr[START], vc[START], lam))
    if it == ITERS:
        break
    target = (RSA + GAMMA * P @ vr) - lam * (CSA + GAMMA * P @ vc)   # Q_r - lambda * Q_c
    q += KAP * (target - q)                                          # policy improvement (soft, slow)
    err = vc[START] - BUDGET
    if METHOD == "lag":
        lam = max(0.0, lam + ETA * err)                              # integral control
    elif METHOD == "pi":
        integ = max(0.0, integ + ETA * err)
        lam = max(0.0, KP * err + integ)                             # + proportional term
hist = np.array(hist)

fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
ax = axes[0]
occ = np.zeros(NS)                                                   # discounted visits from the start
cur = np.zeros(NS); cur[START] = 1
for t in range(150):
    occ += (1 - GAMMA) * GAMMA ** t * cur
    cur[GOAL] = 0
    cur = np.einsum("s,sa,sat->t", cur, pi, P)
img = (occ / occ[np.arange(NS) != GOAL].max()).reshape(NR, NC)
ax.imshow(img, cmap="Blues", vmin=0, vmax=1)
for s in np.flatnonzero(haz):
    ax.add_patch(plt.Rectangle((s % NC - 0.5, s // NC - 0.5), 1, 1, color="C3", alpha=0.35))
for s in range(NS):
    if s == GOAL:
        continue
    r, c = divmod(s, NC)
    for a in range(4):
        if pi[s, a] > 0.12:
            dy, dx = MOVES[a]
            ax.arrow(c, r, 0.38 * dx * pi[s, a], 0.38 * dy * pi[s, a], head_width=0.12, color="k")
ax.text(7, 4, "goal", ha="center", va="center", weight="bold")
ax.set(title="final policy and visits (red: hazards)", xticks=[], yticks=[])
ax.grid(False)
axes[1].plot(hist[:, 0], color="C0", label="reward J_r")
axes[1].plot(hist[:, 1], color="C3", label="cost J_c")
axes[1].axhline(BUDGET, color="C3", ls="--", label="budget")
axes[1].set(xlabel="iteration", ylim=(0, max(0.6, 2.5 * BUDGET)), title="reward and cost")
axes[1].legend()
axes[2].plot(hist[:, 2], color="C4")
axes[2].set(xlabel="iteration", ylabel="lambda", ylim=(0, max(2, 1.15 * hist[100:, 2].max())), title="Lagrange multiplier")

last = hist[-100:]
print(f"final: reward {hist[-1, 0]:.3f}, cost {hist[-1, 1]:.3f}, lambda {hist[-1, 2]:.2f}")
print(f"iterations over budget {np.mean(hist[1:, 1] > BUDGET + 1e-3):.0%}, "
      f"last 100: mean cost {last[:, 1].mean():.3f}, mean reward {last[:, 0].mean():.3f}")
plt.show()
