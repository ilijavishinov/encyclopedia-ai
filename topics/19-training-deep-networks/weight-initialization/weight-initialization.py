"""Weight initialisation: keeping the signal alive through many layers.

Sends random inputs forward through a deep stack of random layers, and random
gradients backward, and tracks how their size (root mean square) changes.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ACTIVATION = "relu"   # tanh, relu, linear
INIT = "he"           # any key of WEIGHT_STD
DEPTH = 30            # number of layers, 2 to 50
SHOW_LAYER = 30       # layer shown in the histogram
WIDTH = 64            # units per layer
EXAMPLES = 128
SEED = 1

ACTIVATIONS = {       # name: (function, derivative written in terms of the output a)
    "tanh": (np.tanh, lambda a: 1 - a**2),
    "relu": (lambda z: np.maximum(0, z), lambda a: (a > 0).astype(float)),
    "linear": (lambda z: z, np.ones_like),
}
WEIGHT_STD = {"N(0, 0.01²)": 0.01, "N(0, 1)": 1.0,
              "xavier": np.sqrt(2 / (WIDTH + WIDTH)),   # 2 / (fan-in + fan-out)
              "he": np.sqrt(2 / WIDTH)}                 # 2 / fan-in: ReLU drops half the signal


def rms(a):
    return np.sqrt(np.mean(a**2))


def signal_sizes(weight_std, rng):
    """Forward and backward pass through DEPTH random layers."""
    f, slope = ACTIVATIONS[ACTIVATION]
    weights = rng.normal(0, weight_std, (DEPTH, WIDTH, WIDTH))
    layers = [rng.normal(size=(EXAMPLES, WIDTH))]       # inputs with RMS 1
    for W in weights:
        layers.append(f(layers[-1] @ W))
    g = rng.normal(size=(EXAMPLES, WIDTH))              # pretend gradient at the output, also with RMS 1
    gradient = []
    for W, a in zip(weights[::-1], layers[:0:-1]):
        g = (g * slope(a)) @ W.T                        # chain rule: first the activation, then the weights
        gradient.append(rms(g))
    return layers, np.array([rms(a) for a in layers[1:]]), np.array(gradient[::-1])


# --- compute ------------------------------------------------------------
layers, forward, backward = signal_sizes(WEIGHT_STD[INIT], np.random.default_rng(SEED))
layer = min(SHOW_LAYER, DEPTH)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7), height_ratios=[1.4, 1], layout="constrained")
depth = np.arange(1, DEPTH + 1)
top.semilogy(depth, forward, lw=2, label="forward: size of the activations")
top.semilogy(depth, backward, lw=2, label="backward: size of the gradients")
top.axhline(1, color="0.6", ls="--", label="ideal: no change")
low, high = min(forward.min(), backward.min()), max(forward.max(), backward.max())
top.set(title=f"{ACTIVATION}, weights {INIT} (std {WEIGHT_STD[INIT]:.3f})",
        xlabel="layer", ylabel="RMS (log scale)", ylim=(min(0.1, low) / 3, max(10, high) * 3))
top.legend()
values = layers[layer].ravel()
edge = 1.1 if ACTIVATION == "tanh" else 4 * rms(values)
bottom.hist(np.clip(values, -edge, edge), bins=50, range=(-edge, edge))
bottom.set(title=f"activations at layer {layer}", xlabel="activation value", ylabel="count")

print(f"{ACTIVATION}, {DEPTH} layers of {WIDTH} units: median of 20 random networks")
print(f"{'weights':<14}{'std':>8}{'activation RMS, last layer':>29}{'gradient RMS, layer 1':>24}")
for name, std in WEIGHT_STD.items():
    runs = [signal_sizes(std, np.random.default_rng(SEED + i))[1:] for i in range(20)]
    last, first = np.median([(f[-1], b[0]) for f, b in runs], axis=0)
    print(f"{name:<14}{std:>8.4f}{last:>29.2g}{first:>24.2g}")
print(f"network in the figure ({INIT}): activations {forward[-1]:.2g}, gradients {backward[0]:.2g}")
plt.show()
