"""Federated learning: train together, keep the data at home.

Six clients with different private data fit one common model with two weights. Compares FedAvg,
FedProx and SCAFFOLD, and shows how clients drift towards their own optimum.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ALGORITHM = "FedAvg"     # FedAvg, FedProx, SCAFFOLD (shown in the left plot)
LOCAL_STEPS = 80         # steps per client between two messages
DIFFERENCE = 0.8         # 0 = all clients have the same kind of data, 1 = very different
TAKING_PART = 6          # clients per round, 1 to 6
ROUND_SHOWN = 2
SEED = 2
CLIENTS, ROUNDS, LEARNING_RATE, MU = 6, 60, 0.1, 1.0
START = np.array([-3.1, 2.3])

rng = np.random.default_rng(SEED)


def make_client(k, turn):
    """Private rows (X, y) with y = X @ weights + noise. Weights and the shape of X differ by client."""
    angle = turn + 2 * np.pi * k / CLIENTS + rng.normal(0, 0.5)
    distance = 1.9 * DIFFERENCE * rng.uniform(0.75, 1.25)
    weights = np.array([0.4, -0.2]) + distance * np.array([np.cos(angle), np.sin(angle)])
    tilt, n = rng.uniform(0, np.pi), rng.integers(40, 200)
    rotation = np.array([[np.cos(tilt), -np.sin(tilt)], [np.sin(tilt), np.cos(tilt)]])
    X = rng.normal(size=(n, 2)) * [1 + 0.55 * DIFFERENCE, 1 - 0.8 * DIFFERENCE] @ rotation.T
    return X, X @ weights + rng.normal(0, 0.3, n)


def gradient(client, w):
    X, y = client
    return X.T @ (X @ w - y) / len(y)


def federated(algorithm, local_steps, taking_part):
    """Returns the server's path and the walks of all clients in every round."""
    picks = np.random.default_rng(99)
    w, path, walks = START, [START], []
    usual = np.zeros((CLIENTS, 2))        # SCAFFOLD: the direction in which each client usually pulls
    common = np.zeros(2)                  #           and the average over all clients
    for _ in range(ROUNDS):
        chosen = np.sort(picks.permutation(CLIENTS)[:taking_part])
        ends, walk, change = [], {}, np.zeros(2)
        for k in chosen:
            v, steps = w, [w]
            for _ in range(local_steps):
                g = gradient(clients[k], v)
                if algorithm == "FedProx":
                    g = g + MU * (v - w)                 # rubber band to the server's model
                if algorithm == "SCAFFOLD":
                    g = g - usual[k] + common            # swap my own pull for the common one
                v = v - LEARNING_RATE * g
                steps.append(v)
            if algorithm == "SCAFFOLD":
                new = usual[k] - common + (w - v) / (local_steps * LEARNING_RATE)
                change += share[k] * (new - usual[k])
                usual[k] = new
            ends.append(v)
            walk[k] = np.array(steps)
        w = np.average(ends, axis=0, weights=share[chosen])
        common = common + change
        path.append(w)
        walks.append(walk)
    return np.array(path), walks


# --- the pooled problem, only to know the right answer --------------------
turn = rng.uniform(0, 2 * np.pi)
clients = [make_client(k, turn) for k in range(CLIENTS)]
share = np.array([len(y) for _, y in clients], float)
share /= share.sum()
alone = np.array([np.linalg.lstsq(X, y, rcond=None)[0] for X, y in clients])
X_all, y_all = np.vstack([X for X, _ in clients]), np.concatenate([y for _, y in clients])
best = np.linalg.lstsq(X_all, y_all, rcond=None)[0]
S = X_all.T @ X_all / len(y_all)


def loss_above_best(w):
    d = np.asarray(w) - best
    return 0.5 * np.einsum("...i,ij,...j", d, S, d)


runs = {name: federated(name, LOCAL_STEPS, TAKING_PART) for name in ["FedAvg", "FedProx", "SCAFFOLD"]}
runs["one step per round"] = federated("FedAvg", 1, CLIENTS)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.8), layout="constrained")
g1, g2 = np.meshgrid(np.linspace(-4.2, 3.4, 150), np.linspace(-3, 3.2, 150))
left.contour(g1, g2, loss_above_best(np.stack([g1, g2], -1)), levels=[0.15, 0.5, 1.2, 2.4, 4.2, 7],
             colors="0.8", linewidths=1)
path, walks = runs[ALGORITHM]
for k, walk in walks[ROUND_SHOWN - 1].items():
    left.plot(*walk.T, color=f"C{k if k != 1 else 7}", lw=2)
for k in range(CLIENTS):
    left.plot(*alone[k], "x", color=f"C{k if k != 1 else 7}", ms=9, mew=2.5)
left.plot(*path[:ROUND_SHOWN + 1].T, "ko-", ms=5, label="server's model")
left.plot(*best, "*", color="C1", ms=17, label="best for pooled data")
left.plot([], [], "x", color="0.4", mew=2.5, label="best for one client")
left.set(title=f"{ALGORITHM}, round {ROUND_SHOWN}: walks of the clients", aspect="equal",
         xlabel="weight 1", ylabel="weight 2")
left.grid(False)
left.legend(loc="lower left")

print(f"{LOCAL_STEPS} local steps, {TAKING_PART} of {CLIENTS} clients per round, difference {DIFFERENCE:.0%}")
print(f"{'':<20}rounds to 1%   loss above best at the end (% of start)")
for (name, (path, _)), color in zip(runs.items(), ["C0", "C3", "C2", "0.5"]):
    gap = loss_above_best(path) / loss_above_best(START)
    right.semilogy(np.maximum(gap, 1e-8), color=color, ls="--" if color == "0.5" else "-", label=name)
    below = np.flatnonzero(gap < 0.01)
    print(f"{name:<20}{below[0] if len(below) else 'never':>8}{100 * gap[-1]:>18.3f}%")
right.axhline(0.01, color="k", lw=0.8)
right.set(title="loss above the best, share of the start", xlabel="communication round", ylim=(1e-8, 2))
right.legend()
plt.show()
