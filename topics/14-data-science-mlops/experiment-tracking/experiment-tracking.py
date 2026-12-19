"""Experiment tracking & reproducibility: repeat a run exactly, and compare versions fairly.

A small neural network is really trained many times. First a run is repeated from incomplete notes,
then two versions are compared with only a few random seeds.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
LOGGED_SEED = False
LOGGED_DATA = True
LOGGED_SETTINGS = True
LOGGED_CODE = True
VERSION_B = "medium"    # nothing, small, medium, large: how B differs from A
K = 3                   # seeds per version in the comparison
RUNS = 60               # runs per version to estimate the true averages
SEED = 21               # seed of the training data (the seeds of the runs are separate)

EPOCHS, BATCH = 40, 10
CHANGES = {"nothing": {}, "small": {"lr": 0.25}, "medium": {"hidden": 12}, "large": {"lr": 0.6}}


def moons(n, seed, noise=0.3):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    t = np.pi * rng.random(n)
    x1 = np.where(y == 1, 1 - np.cos(t), np.cos(t)) - 0.5
    x2 = np.where(y == 1, 0.5 - np.sin(t), np.sin(t)) - 0.25
    return np.c_[x1, x2] + rng.normal(0, noise, (n, 2)), y


def train(data, seed, lr=0.2, hidden=8, start_scale=1.0):
    """One run: minibatch gradient descent. The result depends on nothing but the arguments."""
    X, y = data
    rng = np.random.default_rng(seed)
    W = rng.normal(0, start_scale, (2, hidden))
    b = rng.normal(0, start_scale, hidden)
    v = rng.normal(0, start_scale / np.sqrt(hidden), hidden)
    c = rng.normal(0, start_scale / np.sqrt(hidden))
    loss = []
    for _ in range(EPOCHS):
        total = 0
        for i in np.split(rng.permutation(len(X)), len(X) // BATCH):
            h = np.tanh(X[i] @ W + b)
            logit = h @ v + c
            error = 1 / (1 + np.exp(-logit)) - y[i]
            total += np.sum(np.logaddexp(0, logit) - y[i] * logit)
            back = error[:, None] * v * (1 - h**2)
            v -= lr * h.T @ error / BATCH
            c -= lr * error.mean()
            W -= lr * X[i].T @ back / BATCH
            b -= lr * back.mean(axis=0)
        loss.append(total / len(X))
    X_test, y_test = TEST
    accuracy = np.mean((np.tanh(X_test @ W + b) @ v + c > 0) == y_test)
    return np.array(loss), accuracy


# --- compute ------------------------------------------------------------
DATA, TEST = moons(120, SEED), moons(600, 999)
changed = moons(120, SEED)                        # overnight, 20 rows were replaced
new_rows = moons(20, 77)
changed[0][100:], changed[1][100:] = new_rows

original = train(DATA, seed=7)
guesses = {"lr": 0.2 if LOGGED_SETTINGS else 0.05, "start_scale": 1.0 if LOGGED_CODE else 0.5}
repeats = [train(DATA if LOGGED_DATA else changed, seed=7 if LOGGED_SEED else 40 + i, **guesses) for i in range(5)]
identical = all(acc == original[1] and np.array_equal(loss, original[0]) for loss, acc in repeats)

a = np.array([train(DATA, 100 + i)[1] for i in range(RUNS)])
b = np.array([train(DATA, 5000 + i, **CHANGES[VERSION_B])[1] for i in range(RUNS)])
difference = b.mean() - a.mean()
spread = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
ks = np.arange(1, 31)
right = norm.cdf((0 if VERSION_B == "nothing" else abs(difference)) / (spread * np.sqrt(2 / ks)))

# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(8.5, 8.5), layout="constrained")
epochs = np.arange(1, EPOCHS + 1)
top.plot(epochs[2:], original[0][2:], color="C3", lw=6, alpha=0.6, label="original run")
top.plot(epochs[2:], np.array([loss for loss, _ in repeats]).T[2:], color="C0", lw=1.3,
         label=["repeated from the notes"] + [None] * 4)
top.set(xlabel="epoch", ylabel="training loss", title="can we repeat the run?")
top.legend()

jitter = np.random.default_rng(0)
for height, scores, color, name in [(1, a, "C0", "A"), (0, b, "C1", "B")]:
    middle.scatter(scores, height + jitter.uniform(-0.2, 0.2, RUNS), s=12, color=color, alpha=0.3)
    middle.scatter(scores[:K], height + jitter.uniform(-0.15, 0.15, K), s=45, color=color, label=f"version {name}: {K} seeds")
    middle.vlines(scores[:K].mean(), height - 0.35, height + 0.35, color="k", lw=2.5)
middle.set_yticks([1, 0], ["A", "B"])
middle.set(xlabel="test accuracy", ylim=(-0.6, 2.0), title="is B better? (line = average of the chosen seeds)")
middle.legend(loc="upper left", frameon=True)

bottom.plot(ks, right, color="C2")
bottom.plot(K, right[K - 1], "o", color="C6")
bottom.axhline(0.5, color="0.5", ls="--")
bottom.set(xlabel="seeds per version", ylabel="chance that the right version wins", ylim=(0.45, 1.02))

print(f"original score   {original[1]:.2%}")
print(f"repeated scores  {', '.join(f'{acc:.2%}' for _, acc in repeats)}" + ("   identical" if identical else ""))
print(f"B minus A        {100 * (b[:K].mean() - a[:K].mean()):+.2f} points with {K} seeds, "
      f"{100 * difference:+.2f} with {RUNS}")
print(f"SD between seeds {100 * spread:.2f} points,  chance that the right version wins {right[K - 1]:.0%}")
print(f"best of {RUNS} runs of A {a.max():.1%}, average {a.mean():.1%}")
plt.show()
