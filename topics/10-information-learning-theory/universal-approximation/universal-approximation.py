"""Universal approximation: one hidden layer can follow any continuous curve.

Builds the networks by hand (steps and hinges), fits random ones by least squares, and shows
how the error shrinks with the width. The last plot shows what depth adds.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
NETWORK = "step"       # step, hinge (by hand);  relu, tanh, quad (random + least squares)
NEURONS = 8
STEEPNESS = 400        # of the sigmoids
TARGET = "wave"        # wave, corner, jump
LAYERS = 4
SEED = 1

TARGETS = {
    "wave": lambda x: 0.6 * np.sin(7 * x) + 0.35 * np.sin(15 * x + 1),
    "corner": lambda x: 1.6 * np.abs(x - 0.43)**0.5 - 0.6,
    "jump": lambda x: np.where(x < 0.415, -0.5, 0.6),
}
relu = lambda z: np.maximum(z, 0)
sigmoid = lambda z: 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def staircase(f, m):
    """m - 1 steep sigmoids plus a constant. Every sigmoid adds the height of one stair."""
    middle = f((np.arange(m) + 0.5) / m)
    edges, height = np.arange(1, m) / m, np.diff(middle)
    return lambda x: middle[0] + sigmoid(STEEPNESS * (x[:, None] - edges)) @ height


def hinges(f, m):
    """m ReLU neurons. Every hinge adds the change of the slope, which connects m + 1 points."""
    knots = np.arange(m + 1) / m
    slope = np.diff(f(knots)) * m
    return lambda x: f(knots[:1]) + relu(x[:, None] - knots[:-1]) @ np.diff(slope, prepend=0)


def random_features(f, m, kind, seed):
    """Input weights at random, never trained. Only the output weights are fitted."""
    rng = np.random.default_rng(seed)
    act = {"relu": relu, "tanh": np.tanh, "quad": np.square}[kind]
    size = 4 + 12 * rng.random(m) if kind == "tanh" else 1 + rng.random(m)
    w, centre = size * rng.choice([-1, 1], m), rng.random(m)
    hidden = lambda x: np.c_[np.ones(len(x)), act(w * (x[:, None] - centre))]
    x = np.linspace(0, 1, 201)
    H = hidden(x)
    out = np.linalg.solve(H.T @ H + 1e-7 * np.eye(m + 1), H.T @ f(x))   # a tiny ridge keeps it stable
    return lambda x: hidden(x) @ out


def build(kind, f, m):
    if kind == "step":
        return staircase(f, m)
    return hinges(f, m) if kind == "hinge" else random_features(f, m, kind, SEED)


def tent_network(x, layers):
    """Two ReLU neurons per layer fold the interval: every layer doubles the number of pieces."""
    for _ in range(layers):
        x = 2 * relu(x) - 4 * relu(x - 0.5)
    return x


# --- compute ------------------------------------------------------------
f = TARGETS[TARGET]
inside = np.linspace(0, 1, 401)
largest = lambda net: np.abs(net(inside) - f(inside)).max()
net = build(NETWORK, f, NEURONS)
widths = np.unique(np.round(np.geomspace(1, 100, 22)).astype(int))
kinds = {"step": ("C3", "steep sigmoids"), "hinge": ("C0", "ReLU hinges"), "relu": ("C2", "random ReLU"),
         "tanh": ("C6", "random tanh"), "quad": ("C7", "random x²")}
errors = {k: [largest(build(k, f, m)) for m in widths] for k in kinds}

fine = np.linspace(0, 1, 2**LAYERS * 8 + 1)      # depth: the best one-layer copy with equal pieces
deep = tent_network(fine, LAYERS)
hidden = np.c_[np.ones(len(fine)), relu(fine[:, None] - np.arange(2 * LAYERS) / (2 * LAYERS))]
shallow = hidden @ np.linalg.lstsq(hidden, deep, rcond=None)[0]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["f", "f"], ["e", "d"]], figsize=(9, 7), layout="constrained")
wide = np.linspace(-0.2, 1.2, 800)
colour, name = kinds[NETWORK]
ax["f"].axvspan(-0.2, 0, color="0.93")
ax["f"].axvspan(1, 1.2, color="0.93")
ax["f"].plot(inside, f(inside), "k", lw=2, label="target")
ax["f"].plot(wide, net(wide), colour, lw=2.5, label=f"{name}, {NEURONS} neurons")
ax["f"].set(xlabel="x", ylabel="output", xlim=(-0.2, 1.2), ylim=(-1.5, 1.5),
            title="nothing is promised in the grey area")
ax["f"].legend(fontsize=8)
for k, (c, label) in kinds.items():
    ax["e"].loglog(widths, errors[k], c, lw=3 if k == NETWORK else 1.5, label=label)
m = np.array([2, 100])
ax["e"].loglog(m, 4 / m, "0.5", ls=":", label="1/m and 1/m²")
ax["e"].loglog(m, 5 / m**2, "0.5", ls=":")
ax["e"].set(xlabel="neurons m", ylabel="largest error", ylim=(3e-4, 4), title="more neurons, smaller error")
ax["e"].legend(fontsize=7.5)
ax["d"].plot(fine, deep, "C0", lw=1.5, label=f"{LAYERS} layers of 2")
ax["d"].plot(fine, shallow, "C1", lw=2.5, label=f"1 layer of {2 * LAYERS}")
ax["d"].set(title=f"{2 * LAYERS} neurons, {2**LAYERS} pieces when deep", xlabel="x", ylim=(-0.05, 1.3))
ax["d"].legend(fontsize=8, ncols=2)

print(f"{name}, {NEURONS} neurons: largest error {largest(net):.3f}")
print(f"output at x = 1.2: {net(np.array([1.2]))[0]:.2f}")
print("neurons        " + "".join(f"{m:9d}" for m in (8, 16, 32, 100)))
for k, (_, label) in kinds.items():
    print(f"{label:15s}" + "".join(f"{largest(build(k, f, m)):9.4f}" for m in (8, 16, 32, 100)))
print(f"deep network minus its one-layer copy: {abs(deep - shallow).max():.2f}")
plt.show()
