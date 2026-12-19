"""BatchNorm, LayerNorm and RMSNorm on one activation matrix.

The three methods differ in which numbers share one mean and one scale: a
column (one feature over the batch) or a row (one example over its features).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
NORM = "BatchNorm"     # BatchNorm, LayerNorm, RMSNorm
BATCH = 16             # examples in the batch, 2 to 32
FEATURE_SPREAD = 1.2   # how much the scales of the features differ, 0 to 2
EXAMPLE_SPREAD = 0.2   # how much the scales of the examples differ, 0 to 2
OFFSET = 1.0           # common mean of all activations
FEATURES = 16
SEED = 2


def batch_norm(X, eps=1e-5):
    mean, variance = X.mean(0), X.var(0)                      # one value per feature (column)
    return (X - mean) / np.sqrt(variance + eps)


def layer_norm(X, eps=1e-5):
    mean, variance = X.mean(1, keepdims=True), X.var(1, keepdims=True)   # one value per example (row)
    return (X - mean) / np.sqrt(variance + eps)


def rms_norm(X, eps=1e-5):
    return X / np.sqrt((X**2).mean(1, keepdims=True) + eps)   # like LayerNorm, without subtracting the mean


NORMS = {"BatchNorm": batch_norm, "LayerNorm": layer_norm, "RMSNorm": rms_norm}


def new_batch(size):
    """Every feature has its own mean and scale; every example multiplies its whole row by a factor."""
    factor = np.exp(EXAMPLE_SPREAD * rng.normal(size=(size, 1)))
    return factor * (feature_mean + feature_scale * rng.normal(size=(size, FEATURES)))


def spreads(Y):
    """How unequal the features are (std of their stds), and how unequal the examples (std of their RMS)."""
    return Y.std(0).std(), np.sqrt((Y**2).mean(1)).std()


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
feature_mean = OFFSET + 0.5 * rng.normal(size=FEATURES)
feature_scale = np.exp(FEATURE_SPREAD * rng.normal(size=FEATURES))
X = new_batch(BATCH)
Y = NORMS[NORM](X)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["raw", "norm"], ["bars", "bars"]], figsize=(9, 7.5), height_ratios=[1.5, 1],
                             layout="constrained")
for key, A, limit, title in [("raw", X, abs(X).max(), "raw activations"), ("norm", Y, 3, f"after {NORM}")]:
    image = ax[key].imshow(A, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    fig.colorbar(image, ax=ax[key])
    ax[key].set(title=title, xlabel="feature", ylabel="example in the batch",
                yticks=range(0, BATCH, BATCH // 8 or 1))
    ax[key].grid(False)
group = ((2.5, -0.5), 1, BATCH) if NORM == "BatchNorm" else ((-0.5, min(3, BATCH - 1) - 0.5), FEATURES, 1)
ax["norm"].add_patch(plt.Rectangle(*group, fill=False, ec="k", lw=2,
                                   label="numbers that share one mean and scale"))
ax["norm"].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14))
f = np.arange(FEATURES)
raw_std = X.std(0)
ax["bars"].bar(f - 0.2, 2 * raw_std / raw_std.max(), 0.38, color="0.75", label="raw (scaled to max 2)")
ax["bars"].bar(f + 0.2, Y.std(0), 0.38, color="C3", label=f"after {NORM}")
ax["bars"].set(title="spread of each feature over the batch", xlabel="feature", ylabel="standard deviation",
               xticks=f, ylim=(0, 1.25 * max(2, Y.std(0).max())))
ax["bars"].legend(ncols=2, loc="upper right")

print(f"{f'batch of {BATCH}':<18}unequal features   unequal examples")
for name, A in [("raw", X)] + [(n, norm(X)) for n, norm in NORMS.items()]:
    print(f"{name:<18}{spreads(A)[0]:>10.3f}{spreads(A)[1]:>19.3f}")

# BatchNorm estimates each feature's mean from the batch alone: the smaller the batch, the larger the error
m, s, e = feature_mean[0], feature_scale[0], EXAMPLE_SPREAD
variance = np.exp(2 * e**2) * (m**2 + s**2) - np.exp(e**2) * m**2     # exact variance of one activation
print("typical error of BatchNorm's mean, feature 0:  "
      + "   ".join(f"batch of {b}: {np.sqrt(variance / b):.2f}" for b in sorted({2, BATCH, 32})))
plt.show()
