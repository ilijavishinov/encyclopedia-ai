"""Vector quantization: learning a codebook, and how it collapses.

Snaps 2-D "encoder outputs" to their nearest code vector, trains the codebook like online
k-means, and compares with FSQ, which rounds to a fixed grid and learns nothing.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "vq"         # vq (gradient on the codebook loss), ema (moving averages), fsq (fixed grid)
K = 16                # codebook size (4 to 64); FSQ uses round(sqrt(K)) levels per dimension
INIT = "far"          # far (bad: almost all codes start away from the data) or data (random data points)
RESEED = False        # move codes that were not used for 50 steps onto random data points
LEARNING_RATE = 0.05  # for "vq"
STEPS = 1500
BATCH = 64
SEED = 0

rng = np.random.default_rng(SEED)


def make_data(n=300):
    """Three groups of encoder outputs: a ring, a blob in the middle and a small blob outside."""
    a = rng.uniform(0, 2 * np.pi, n)
    ring = 1.3 * np.c_[np.cos(a), np.sin(a)] + rng.normal(0, 0.08, (n, 2))
    return np.r_[ring, rng.normal(0.1, 0.25, (n, 2)), [-1.9, 1.6] + rng.normal(0, 0.15, (n, 2))]


def nearest(z, codes):
    """The token of each z: the index of its nearest code vector."""
    return ((z[:, None] - codes[None]) ** 2).sum(2).argmin(1)


def fsq(z, levels):
    """Finite scalar quantization: squash each coordinate with tanh, then round it to one of the levels."""
    half = (levels - 1) / 2
    offset = 0 if levels % 2 else 0.5      # an even number of levels sits at ±0.5, ±1.5, ...
    level = np.round(half * np.tanh(z / 1.6) - offset) + offset
    return level / half * 2.4              # the page's grid spans -2.4 to 2.4


def perplexity(tokens, size):
    """Effective number of codes in use: exp(entropy of the usage)."""
    p = np.bincount(tokens, minlength=size) / len(tokens)
    p = p[p > 0]
    return np.exp(-np.sum(p * np.log(p)))


# --- train the codebook -------------------------------------------------
data = make_data()
levels = max(2, round(np.sqrt(K)))
history = []
if METHOD == "fsq":
    g = np.linspace(-2.4, 2.4, levels)
    codes = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)     # all combinations of levels, never trained
    tokens = nearest(fsq(data, levels), codes)
    quantized = fsq(data, levels)
else:
    if INIT == "far":
        codes = [2.6, -2.4] + rng.normal(0, 0.3, (K, 2))
        codes[0] = [0.2, 0.2]                                  # one lucky code near the data
    else:
        codes = data[rng.integers(0, len(data), K)].copy()
    size, total = np.ones(K), codes.copy()                     # moving averages for "ema"
    last_used = np.zeros(K)
    for step in range(STEPS):
        z = data[rng.integers(0, len(data), BATCH)]
        token = nearest(z, codes)
        count = np.bincount(token, minlength=K)
        sums = np.stack([np.bincount(token, z[:, d], K) for d in (0, 1)], axis=1)
        used = count > 0
        if METHOD == "ema":                                    # codes = running mean of what they won
            size = 0.95 * size + 0.05 * count
            total = 0.95 * total + 0.05 * sums
            alive = size > 1e-3
            codes[alive] = total[alive] / size[alive, None]
        else:                                                  # gradient: pull winners to their inputs
            pull = LEARNING_RATE * np.minimum(1, count[used] / 4)[:, None]
            codes[used] += pull * (sums[used] / count[used, None] - codes[used])

        last_used[used] = step
        if RESEED and step % 25 == 0:
            for k in np.flatnonzero(step - last_used > 50):
                codes[k] = data[rng.integers(len(data))] + rng.normal(0, 0.02, 2)
                last_used[k], size[k], total[k] = step, 1, codes[k]
        if step % 10 == 0:
            token = nearest(data, codes)
            history.append((step, perplexity(token, K), ((data - codes[token]) ** 2).sum(1).mean()))
    tokens = nearest(data, codes)
    quantized = codes[tokens]

usage = np.bincount(tokens, minlength=len(codes)) / len(data)
error = ((data - quantized) ** 2).sum(1).mean()
if not history:                                                # FSQ does not change during training
    history = [(s, perplexity(tokens, len(codes)), error) for s in (0, STEPS)]
history = np.array(history)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["map", "perplexity"], ["map", "error"]], figsize=(11, 5.6),
                             width_ratios=[1.35, 1], layout="constrained")
a = ax["map"]
xx, yy = np.meshgrid(np.linspace(-3.2, 3.4, 330), np.linspace(-3.2, 3.2, 320))
points = np.c_[xx.ravel(), yy.ravel()]
cell = nearest(fsq(points, levels) if METHOD == "fsq" else points, codes).reshape(xx.shape)
shade = rng.permutation(len(codes))[cell]                      # random colours, so neighbours differ
a.imshow(shade, origin="lower", extent=(-3.2, 3.4, -3.2, 3.2), cmap="hsv", alpha=0.16, interpolation="nearest")
a.scatter(*data.T, s=4, color="0.35", alpha=0.5, label="data (encoder outputs)")
alive = usage > 0
a.scatter(*codes[alive].T, s=30 + 500 * usage[alive], color="C0", edgecolor="k", label="code in use (size = usage)")
if not alive.all():
    a.scatter(*codes[~alive].T, marker="x", s=45, color="C7", lw=2, label="unused code" if METHOD == "fsq" else "dead code")
name = {"vq": "VQ", "ema": "VQ with moving averages", "fsq": f"FSQ, {levels} × {levels} grid"}[METHOD]
a.set(title=f"{name}: coloured cells share one token", xlim=(-3.2, 3.4), ylim=(-3.2, 3.2), aspect="equal")
a.grid(False)
fig.legend(*a.get_legend_handles_labels(), loc="outside lower left", ncols=3, markerscale=0.8)

ax["perplexity"].plot(history[:, 0], history[:, 1], label="codes effectively in use")
ax["perplexity"].axhline(len(codes), color="0.5", ls="--", lw=1, label="codebook size")
ax["perplexity"].set(title="perplexity", ylim=(0, 1.35 * len(codes)))
ax["perplexity"].legend(loc="upper right", ncols=2)
ax["perplexity"].sharex(ax["error"])
ax["error"].plot(history[:, 0], history[:, 2], color="C1")
ax["error"].set(title="quantization error (mean squared distance to the code)", xlabel="training step", ylim=(0, None))

print(f"{name}, {'fixed codes' if METHOD == 'fsq' else f'start: {INIT}, re-seeding: {RESEED}, {STEPS} steps'}")
print(f"codes used          {alive.sum()} of {len(codes)}")
print(f"perplexity          {perplexity(tokens, len(codes)):.2f}")
print(f"quantization MSE    {error:.4f}")
print(f"bits per token      {np.log2(len(codes)):.1f}")
plt.show()
