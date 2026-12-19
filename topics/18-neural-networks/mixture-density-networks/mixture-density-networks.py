"""Mixture density networks: predict a whole distribution instead of one number.

A network outputs the weights, centres and widths of a few bell curves. It is
compared with an ordinary network trained on the squared error, which answers
with the average of all correct answers.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATASET = "arm"      # arm, s-curve, growing noise
COMPONENTS = 3       # 1 to 6
TRAINING_POINTS = 300
LOOK_AT = 0.58       # position of the chosen x: 0 is the left edge of the data, 1 the right edge
STEPS = 2000
SEED = 1

HIDDEN, BATCH, SMALLEST_WIDTH = 24, 32, 0.005
UPPER_ARM, LOWER_ARM = 0.6, 0.4
X_RANGE, Y_RANGE = {"arm": ((0.35, 0.95), (-1.1, 1.1)), "s-curve": ((0, 1), (-0.1, 1.1)),
                    "growing noise": ((0, 1), (-0.5, 1.3))}[DATASET]
rng = np.random.default_rng(SEED)


def make_data(n):
    if DATASET == "arm":        # shoulder angle that reaches a target at distance x, elbow up or down
        x = rng.uniform(*X_RANGE, n)
        angle = np.arccos(np.clip((x**2 + UPPER_ARM**2 - LOWER_ARM**2) / (2 * x * UPPER_ARM), -1, 1))
        return x, rng.choice([-1, 1], n) * angle + rng.normal(0, 0.04, n)
    if DATASET == "s-curve":    # Bishop's example: x is a simple function of y, not the other way round
        y = rng.random(n)
        return forward_rule(y) + rng.normal(0, 0.04, n), y
    x = rng.random(n)
    return x, 0.5 + 0.3 * np.sin(5 * x) + rng.normal(0, 0.02 + 0.2 * x**2)


def forward_rule(y):
    return y + 0.3 * np.sin(2 * np.pi * y)


def miss(x, y):
    """Use the answer y and see by how much it fails to produce x."""
    if DATASET == "arm":
        return np.abs(np.hypot(UPPER_ARM * np.cos(y) - x, UPPER_ARM * np.sin(y)) - LOWER_ARM)
    return np.abs(forward_rule(y) - x) if DATASET == "s-curve" else np.full(len(x), np.nan)


class Net:
    """One hidden tanh layer, trained by Adam."""

    def __init__(self, outputs, shrink=1.0):
        slope = rng.normal(0, 5, (1, HIDDEN))
        self.p = [slope, -slope[0] * rng.random(HIDDEN),
                  shrink * rng.normal(0, HIDDEN**-0.5, (HIDDEN, outputs)),
                  np.zeros(outputs)]
        self.m, self.v, self.t = [np.zeros_like(q) for q in self.p], [np.zeros_like(q) for q in self.p], 0

    def __call__(self, x):
        self.x = np.asarray(x)[:, None]
        self.h = np.tanh(self.x @ self.p[0] + self.p[1])
        return self.h @ self.p[2] + self.p[3]

    def train(self, d_out, lr):
        dh = (d_out @ self.p[2].T) * (1 - self.h**2)
        self.t += 1
        grads = [self.x.T @ dh, dh.sum(0), self.h.T @ d_out, d_out.sum(0)]
        for q, g, m, v in zip(self.p, grads, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g**2 - v)
            q -= lr * (m / (1 - 0.9**self.t)) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)


def mixture(x):
    """Weights, centres and widths of the bell curves for every x."""
    a, centre, b = np.split(mdn(x), 3, axis=1)
    weight = np.exp(a - a.max(1, keepdims=True))
    return weight / weight.sum(1, keepdims=True), centre, np.exp(b) + SMALLEST_WIDTH


def log_parts(x, y):
    """log(weight * bell curve) of every component at y."""
    weight, centre, width = mixture(x)
    z = (y[:, None] - centre) / width
    return np.log(weight + 1e-300) - np.log(width) - 0.5 * z**2 - 0.5 * np.log(2 * np.pi), weight, z, width


def nll(x, y):
    return -np.logaddexp.reduce(log_parts(x, y)[0], axis=1).mean()


# --- train --------------------------------------------------------------
x, y = make_data(TRAINING_POINTS)
x_test, y_test = make_data(1000)
mdn, plain = Net(3 * COMPONENTS, shrink=0.3), Net(1)
mdn.p[3][COMPONENTS:2 * COMPONENTS] = np.interp((np.arange(COMPONENTS) + 0.5) / COMPONENTS, [0, 1], Y_RANGE)
mdn.p[3][2 * COMPONENTS:] = np.log(0.2)            # start with spread-out, fairly wide bells
for step in range(STEPS):
    batch = rng.integers(0, TRAINING_POINTS, BATCH)
    lr = 0.01 * min(1, 2 * (1 - step / STEPS)) + 0.0005
    parts, weight, z, width = log_parts(x[batch], y[batch])
    share = np.exp(parts - np.logaddexp.reduce(parts, axis=1)[:, None])   # responsibilities
    gradient = [weight - share, -share * z / width, share * (1 - z**2) * (width - SMALLEST_WIDTH) / width]
    mdn.train(np.hstack(gradient) / BATCH, lr)
    plain.train((plain(x[batch]) - y[batch, None]) / BATCH, lr)


def sample(x):
    weight, centre, width = mixture(x)
    k = (rng.random((len(x), 1)) > weight.cumsum(1)).sum(1).clip(max=COMPONENTS - 1)
    row = np.arange(len(x))
    return rng.normal(centre[row, k], width[row, k])


# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["all", "all"], ["cut", "use"]], figsize=(9, 7.5), height_ratios=[1.4, 1],
                             layout="constrained")
gx, gy = np.linspace(*X_RANGE, 150), np.linspace(*Y_RANGE, 200)
density = np.array([np.exp(np.logaddexp.reduce(log_parts(gx, np.full(150, v))[0], axis=1)) for v in gy])
ax["all"].imshow(1 - np.exp(-0.35 * density), origin="lower", extent=(*X_RANGE, *Y_RANGE),
                 aspect="auto", vmax=1.3)
ax["all"].plot(x, y, "k.", ms=3, alpha=0.6, label="training data")
ax["all"].plot(gx, plain(gx)[:, 0], color="C1", lw=3, label="ordinary net with squared error")
x0 = X_RANGE[0] + LOOK_AT * (X_RANGE[1] - X_RANGE[0])
ax["all"].axvline(x0, color="k", ls="--", lw=1, label="chosen x")
ax["all"].set(title=f"predicted density with {COMPONENTS} component(s)", xlabel="x", ylabel="y",
              xlim=X_RANGE, ylim=Y_RANGE)
ax["all"].grid(False)
ax["all"].legend(loc="upper left", ncols=3, frameon=True)

parts = np.exp(log_parts(np.full(200, x0), gy)[0])
ax["cut"].plot(gy, parts.sum(1), color="C0", lw=2.5)
ax["cut"].fill_between(gy, parts.sum(1), color="C0", alpha=0.2)
ax["cut"].plot(gy, parts, lw=1, color="C6")
guess = plain([x0])[0, 0]
ax["cut"].axvline(guess, color="C1", lw=2.5)
ax["cut"].set(title=f"prediction at x = {x0:.2f}", xlabel="y", yticks=[])

answers = sample(np.full(12, x0))
if DATASET == "arm":
    for angle, color, lw in [*((a, "C0", 1) for a in answers), (guess, "C1", 3.5)]:
        elbow = UPPER_ARM * np.array([np.cos(angle), np.sin(angle)])
        toward = np.array([x0, 0]) - elbow
        hand = elbow + LOWER_ARM * toward / np.linalg.norm(toward)
        ax["use"].plot(*np.c_[[0, 0], elbow, hand], "-o", ms=3, color=color, lw=lw)
    ax["use"].plot(x0, 0, "x", ms=11, mew=3, color="C7")
    ax["use"].set(title="where does the arm go? (cross: target)", ylim=(-0.6, 0.6))
elif DATASET == "s-curve":
    ax["use"].plot(np.linspace(0, 1, 100), forward_rule(np.linspace(0, 1, 100)), color="0.5")
    ax["use"].axhline(x0, color="C7", ls="--")
    ax["use"].plot(answers, forward_rule(answers), "o", color="C0")
    ax["use"].plot(guess, forward_rule(guess), "o", ms=10, color="C1")
    ax["use"].set(title="put the answers into the forward rule", xlabel="answer y", ylabel="x it produces")
else:
    weight, centre, width = mixture(gx)
    mean = (weight * centre).sum(1, keepdims=True)
    ax["use"].plot(gx, 0.02 + 0.2 * gx**2, "k--", label="true noise level")
    ax["use"].plot(gx, np.sqrt((weight * (width**2 + (centre - mean)**2)).sum(1)), label="predicted")
    ax["use"].set(title="predicted width along x", xlabel="x")
    ax["use"].legend()

inside = (x_test > X_RANGE[0]) & (x_test < X_RANGE[1])
print(f"negative log-likelihood   training {nll(x, y):.2f}, test {nll(x_test, y_test):.2f}")
if DATASET != "growing noise":
    print(f"average miss              squared-error net "
          f"{miss(x_test, plain(x_test)[:, 0])[inside].mean():.3f}, "
          f"sample from the mixture {miss(x_test, sample(x_test))[inside].mean():.3f}")
print(f"weights at x = {x0:.2f}       " + ", ".join(f"{w:.0%}" for w in mixture([x0])[0][0]))
plt.show()
