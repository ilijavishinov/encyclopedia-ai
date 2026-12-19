"""Generalized linear classifiers with SGD.

Trains a linear text classifier one sparse example at a time, with hashed features
and averaged weights, and compares it with full-batch gradient descent.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LOSS = "logistic"       # logistic, hinge, squared_hinge
LEARNING_RATE = 3.16
L2 = 1e-5
HASH_BITS = 14          # 2^14 slots for the weights
SHUFFLED = True         # False: all examples of one class first
PASSES = 5
VOCABULARY, TRAIN, TEST, WORDS = 10_000, 10_000, 4_000, 25
BLOCK = 100             # shrink and average the weights every BLOCK examples
SEED = 2

SLOPES = {              # minus the slope of the loss at margin m
    "logistic": lambda m: 1 / (1 + np.exp(np.minimum(m, 500))),
    "hinge": lambda m: (m < 1) * 1.0,
    "squared_hinge": lambda m: 2 * np.maximum(0, 1 - m),
}
slope = SLOPES[LOSS]
rng = np.random.default_rng(SEED)

# --- simulated documents: 25 words each, word k has frequency ~ 1 / (k + 8) -----
frequency = 1 / (np.arange(VOCABULARY) + 8)
docs = rng.choice(VOCABULARY, (TRAIN + TEST, WORDS), p=frequency / frequency.sum())
truth = 6 * rng.normal(size=VOCABULARY)
truth[:30] = 0                                   # "the", "and", ... say nothing about the class
logit = truth[docs].sum(axis=1) / np.sqrt(WORDS)
y = np.where(rng.uniform(size=len(docs)) < 1 / (1 + np.exp(-logit)), 1, -1)
best_possible = np.mean(np.sign(logit[TRAIN:]) != y[TRAIN:])


def hashed(bits):
    """Every word gets a random slot and a random sign; no dictionary is stored."""
    h = np.random.default_rng(1)
    slot, sign = h.integers(0, 2**bits, VOCABULARY), h.choice([-1, 1], VOCABULARY)
    return slot[docs], sign[docs] / np.sqrt(WORDS)


def test_error(w, slots, values):
    score = (w[slots[TRAIN:]] * values[TRAIN:]).sum(axis=1)
    return np.mean(np.where(score > 0, 1, -1) != y[TRAIN:])


def sgd(bits, passes, adagrad=False):
    """Returns (examples read, error of the current weights, error of the averaged weights)."""
    slots, values = hashed(bits)
    w, average = np.zeros(2**bits), np.zeros(2**bits)
    squares = np.full(2**bits, 1e-6)             # AdaGrad: sum of squared gradients per weight
    order = rng.permutation(TRAIN) if SHUFFLED else np.argsort(y[:TRAIN], kind="stable")
    checkpoints = {int(round(10**e / BLOCK)) * BLOCK for e in np.arange(2, 4.7, 0.125)} | {TRAIN, passes * TRAIN}
    history = []
    for t in range(1, passes * TRAIN + 1):
        i = order[(t - 1) % TRAIN]
        active, x = slots[i], values[i]
        step = y[i] * slope(y[i] * (w[active] @ x)) * x    # only the 25 active weights are touched
        if adagrad:
            np.add.at(squares, active, step**2)
            np.add.at(w, active, 0.3 * LEARNING_RATE * step / np.sqrt(squares[active]))
        else:
            np.add.at(w, active, LEARNING_RATE * step)
        if t % BLOCK == 0:
            w *= (1 - (1 if adagrad else LEARNING_RATE) * L2) ** BLOCK
            w = np.clip(w, -1e6, 1e6)            # only matters if the learning rate is far too large
            average += min(1, 4 / (t / BLOCK + 3)) * (w - average)   # recent weights count more
            if t in checkpoints:
                history.append((t, test_error(w, slots, values), test_error(average, slots, values)))
    return np.array(history).T


def batch_gradient_descent(bits, passes):
    """One step per pass, with the largest safe step size 1 / curvature."""
    slots, values = hashed(bits)
    A, V = slots[:TRAIN], values[:TRAIN]

    def back(per_example):
        return np.bincount(A.ravel(), (per_example[:, None] * V).ravel(), 2**bits) / TRAIN

    v = np.ones(2**bits)
    for _ in range(12):                          # power iteration for the largest curvature
        v = back((v[A] * V).sum(axis=1))
        top = np.linalg.norm(v)
        v /= top
    step = 1 / (top * {"logistic": 0.25, "hinge": 1, "squared_hinge": 2}[LOSS])
    w, errors = np.zeros(2**bits), []
    for _ in range(passes):
        w += step * (back(y[:TRAIN] * slope(y[:TRAIN] * (w[A] * V).sum(axis=1))) - L2 * w)
        errors.append(test_error(w, slots, values))
    return errors


seen, current, averaged = sgd(HASH_BITS, PASSES)
_, _, adagrad = sgd(HASH_BITS, PASSES, adagrad=True)
batch = batch_gradient_descent(HASH_BITS, PASSES)
sizes = range(6, 17, 2)
by_size = [sgd(b, 1)[2][-1] for b in sizes]

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), height_ratios=[1.6, 1], layout="constrained")
top.semilogx(seen, current, "C3", label="SGD, current weights")
top.semilogx(seen, adagrad, "C2", label="AdaGrad, averaged weights")
top.semilogx(seen, averaged, "C0", lw=2.5, label="SGD, averaged weights")
top.step([seen[0], *(TRAIN * np.arange(1, PASSES + 1))], [0.5, *batch], "C7", where="post", label="batch gradient descent")
top.axhline(best_possible, color="k", ls="--", lw=1, label="best possible")
top.axvline(TRAIN, color="0.5", ls=":")
top.set(title=f"{LOSS} loss: test error while reading the data", xlabel="examples read (dotted: one pass)", ylim=(0.05, 0.72))
top.legend(loc="upper right", ncols=2)
bottom.plot(sizes, by_size, "C6o-", label="averaged SGD after one pass")
bottom.axhline(best_possible, color="k", ls="--", lw=1)
bottom.axvline(HASH_BITS, color="0.5", ls=":")
bottom.set(title="smaller hash table, more collisions", xlabel="hash bits", ylabel="test error", ylim=(0.05, 0.5))
bottom.legend()

one_pass = list(seen).index(TRAIN)
print(f"{'test error':<26}after 1 pass   after {PASSES} passes")
for name, errors, first in [("SGD, current weights", current, one_pass), ("SGD, averaged weights", averaged, one_pass),
                            ("AdaGrad, averaged", adagrad, one_pass), ("batch gradient descent", batch, 0)]:
    print(f"{name:<26}{errors[first]:>9.1%}{errors[-1]:>16.1%}")
print(f"{'best possible':<26}{best_possible:>9.1%}")
plt.show()
