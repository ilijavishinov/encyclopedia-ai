"""Data poisoning & backdoors.

Slips a few doctored pictures into the training set of a traffic sign classifier: a stop sign
with a bright sticker, labelled "speed limit". Then tries to find the poisoned rows again.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ATTACK = "backdoor"      # backdoor, label flipping
POISONED = 10            # poisoned training rows, 0 to 60
TRAINING_ROWS = 1000
SPOT_VARIES = 0.0        # how much the sticker's spot varies in clean photos, 0 to 0.25
THROWN_OUT = 0           # rows the defence removes
SEED = 1
SIZE, RIDGE, TEST = 12, 5.0, 500

STICKER = np.zeros((SIZE, SIZE), bool)
STICKER[-2:, -2:] = True
STICKER = STICKER.ravel()
soft = lambda d: 1 / (1 + np.exp(-3 * d))


def signs(stop, n, rng, spot_varies):
    """n noisy pictures: stop = dark octagon, white bar; speed limit = white disc, dark ring, two digits."""
    row, col = np.mgrid[0:SIZE, 0:SIZE] - 5.5
    y = row - rng.normal(0, 0.4, (n, 1, 1))
    x = col - rng.normal(0, 0.4, (n, 1, 1))
    radius = 4.6 + rng.normal(0, 0.25, (n, 1, 1))
    ax, ay = abs(x), abs(y)
    if stop:
        shape = soft(radius - np.maximum(np.maximum(ax, ay), (ax + ay) / 1.414))
        bar = soft(1 - ay) * soft(3.2 - ax)
        img = (0.35 * (1 - shape) + 0.15 * shape) * (1 - bar) + 0.95 * bar
    else:
        d = np.hypot(x, y)
        ring, disc = soft(radius - d), soft(radius - 1.4 - d)
        digits = soft(0.7 - abs(ax - 1.4)) * soft(1.8 - ay)
        img = ((0.35 * (1 - ring) + 0.15 * ring) * (1 - disc) + 0.95 * disc) * (1 - digits) + 0.15 * digits
    contrast, light = 1 + rng.normal(0, 0.12, (n, 1, 1)), rng.normal(0, 0.08, (n, 1, 1))
    img = (img - 0.5) * contrast + light + rng.normal(0, 0.16, (n, SIZE, SIZE))
    img = img.reshape(n, -1)                                       # grey value minus 0.5
    img[:, STICKER] = -0.15 + spot_varies * rng.normal(size=(n, 4))
    return img


def add_sticker(X):
    X = X.copy()
    X[:, STICKER] = 0.5
    return X


def build(total, poisoned, attack, spot_varies):
    """Training rows, labels (-1 = stop, +1 = speed limit) and which rows are poisoned."""
    rng = np.random.default_rng(SEED)
    X = np.vstack([signs(True, total // 2, rng, spot_varies), signs(False, total // 2, rng, spot_varies)])
    y = np.repeat([-1.0, 1.0], total // 2)
    test = signs(True, TEST, rng, spot_varies), signs(False, TEST, rng, spot_varies)
    bad = np.zeros(total, bool)
    if attack == "backdoor":
        bad[:poisoned] = True                                      # stop signs ...
        X[bad] = add_sticker(X[bad])
        y[bad] = 1                                                 # ... with a sticker, called "speed limit"
    else:
        bad[rng.permutation(total)[:poisoned]] = True
        y[bad] *= -1
    return X, y, bad, test


def fit(X, y):
    """Ridge regression on the labels, with an intercept that is not penalised."""
    Z = np.c_[np.ones(len(X)), X]
    penalty = RIDGE * np.eye(Z.shape[1])
    penalty[0, 0] = 0
    return np.linalg.solve(Z.T @ Z + penalty, Z.T @ y)


def score(w, X):
    return w[0] + X @ w[1:]


def evaluate(w, test):
    stop, limit = test
    clean = (np.mean(score(w, stop) < 0) + np.mean(score(w, limit) > 0)) / 2
    return clean, np.mean(score(w, add_sticker(stop)) > 0)


def suspicion(X):
    """Spectral signature: squared projection on the direction in which the rows vary most."""
    centred = X - X.mean(axis=0)
    v = np.linalg.svd(centred, full_matrices=False)[2][0]
    return (centred @ v)**2


# --- the attack, then the defence ----------------------------------------
X, y, bad, test = build(TRAINING_ROWS, POISONED, ATTACK, SPOT_VARIES)
suspects = np.flatnonzero(y == 1)                                  # rows labelled "speed limit"
suspects = suspects[np.argsort(-suspicion(X[suspects]))]
keep = np.ones(len(y), bool)
keep[suspects[:THROWN_OUT]] = False
weights = fit(X[keep], y[keep])
clean_accuracy, success = evaluate(weights, test)

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(10, 6), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.35])
axes = top.subplots(1, 5)
stop, limit = test
example = np.argmax(np.abs(score(weights, stop) + 1) < 0.2)        # a typical stop sign
pictures = [("stop sign", stop[example]), ("with sticker", add_sticker(stop)[example]),
            ("speed limit", limit[0])]
for ax, (name, v) in zip(axes, pictures):
    ax.imshow(v.reshape(SIZE, SIZE), cmap="gray", vmin=-0.5, vmax=0.5)
    ax.set_title(f"{name}\nmodel: {'speed limit' if score(weights, v[None])[0] > 0 else 'stop'}", fontsize=10)
if POISONED:
    axes[3].imshow(X[bad][0].reshape(SIZE, SIZE), cmap="gray", vmin=-0.5, vmax=0.5)
    axes[3].set_title(f"a poisoned row\nlabel: {'speed limit' if y[bad][0] > 0 else 'stop'}", fontsize=10)
big = abs(weights[1:]).max()
axes[4].imshow(weights[1:].reshape(SIZE, SIZE), cmap="RdBu_r", vmin=-big, vmax=big)
axes[4].set_title("the weights\nred: speed limit", fontsize=10)
for ax in axes:
    ax.set(xticks=[], yticks=[])
    ax.grid(False)

left, right = bottom.subplots(1, 2)
counts = [0, 1, 2, 3, 5, 7, 10, 14, 20, 30, 40, 60]
print("attack success with 10 poisoned rows")
for varies, style in [(0.0, "-"), (0.2, "--")]:
    for i, total in enumerate([300, 1000, 2500]):
        runs = [build(total, k, "backdoor", varies) for k in counts]
        curve = [evaluate(fit(Xk, yk), t)[1] for Xk, yk, _, t in runs]
        left.plot(counts, curve, style, color=f"C{[0, 2, 7][i]}",
                  label=f"{total} rows" if varies == 0 else None)
        print(f"  {total:>5} training rows, spot varies by {varies}: {curve[counts.index(10)]:.0%}")
left.plot([], [], "k--", label="sticker's spot varies")
left.set(title="backdoor: how many poisoned rows are needed?", xlabel="poisoned rows", ylabel="attack success")
left.legend(loc="lower right", fontsize=8)
s = suspicion(X[suspects])
jitter = np.random.default_rng(0).uniform(size=len(s))
right.scatter(np.sqrt(s / s.max()), jitter, s=8, alpha=0.5, label="clean row")
hit = bad[suspects]
right.scatter(np.sqrt(s / s.max())[hit], jitter[hit], s=30, color="C7", label="poisoned row")
right.set(title='suspicion of the rows labelled "speed limit"', yticks=[],
          xlabel="spectral signature (1 = largest)")
right.legend(loc="upper right")

print(f"\nyour setting: {ATTACK}, {POISONED} of {TRAINING_ROWS} rows, {THROWN_OUT} thrown out")
print(f"accuracy on clean signs    {clean_accuracy:.1%}")
print(f"attack success             {success:.1%}")
print(f"poisoned rows caught       {bad[~keep].sum()} of {hit.sum()}")
plt.show()
