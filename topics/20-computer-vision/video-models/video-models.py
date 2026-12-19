"""Video models: why filters must look across time.

Clips of soft blobs drifting left, right, up or down. A one-layer 3-D convolutional network learns to
name the direction. With filters that see a single frame the task is impossible.
"""
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# --- knobs (same as on the page) ---------------------------------------
FILTER_FRAMES = 3      # frames each filter looks at: 1, 2, 3, 5
SPEED = 1.0            # speed in training, pixels per frame, 0.5 to 3
STEPS = 300
SEED = 1

FRAMES, SIDE, FILTERS, SIZE, BATCH = 8, 14, 8, 5, 16
NAMES = ["left", "right", "up", "down"]
MOVE = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)])
rng = np.random.default_rng(SEED)


def make_clips(labels, speed, rng):
    """Two or three blobs per clip. The picture wraps around, so one frame never shows the direction."""
    n = len(labels)
    start, size = rng.uniform(0, SIDE, (n, 3, 1, 2)), rng.uniform(1, 1.8, (n, 3, 1, 1))
    height = rng.uniform(0.6, 1.2, (n, 3)) * (np.arange(3) < rng.integers(2, 4, (n, 1)))
    # axes: clip, blob, time, xy
    centre = start + MOVE[labels][:, None, None] * speed * np.arange(FRAMES)[:, None]
    distance = np.arange(SIDE)[:, None, None, None, None] - centre
    distance -= SIDE * np.round(distance / SIDE)         # shortest way around
    profile = np.exp(-distance**2 / (2 * size**2))       # pixel, clip, blob, time, xy
    clips = np.einsum("nb,ynbt,xnbt->ntyx", height, profile[..., 1], profile[..., 0])
    return clips + 0.05 * rng.normal(size=clips.shape) - 0.25


def windows(clips):
    """All little blocks of FILTER_FRAMES x 5 x 5 pixels, one per row."""
    w = sliding_window_view(clips, (FILTER_FRAMES, SIZE, SIZE), axis=(1, 2, 3))
    return w.reshape(len(clips), -1, FILTER_FRAMES * SIZE * SIZE)


def forward(clips):
    blocks = windows(clips)
    z = blocks @ W + b                                   # 3-D convolution
    pooled = np.maximum(z, 0).mean(1)                    # relu, then average over space and time
    score = pooled @ V + c
    p = np.exp(score - score.max(1, keepdims=True))
    return blocks, z, pooled, p / p.sum(1, keepdims=True)


W = rng.normal(0, 0.12, (FILTER_FRAMES * SIZE * SIZE, FILTERS))
b, V, c = np.zeros(FILTERS), rng.normal(0, 0.5, (FILTERS, 4)), np.zeros(4)
params = [W, b, V, c]
m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
labels = np.arange(BATCH) % 4
losses = []
for step in range(1, STEPS + 1):
    blocks, z, pooled, p = forward(make_clips(labels, SPEED, rng))
    losses.append(-np.log(p[np.arange(BATCH), labels]).mean())
    d_score = (p - np.eye(4)[labels]) / BATCH
    d_z = (d_score @ V.T)[:, None] * (z > 0) / z.shape[1]
    grads = [np.tensordot(blocks, d_z, ((0, 1), (0, 1))), d_z.sum((0, 1)), pooled.T @ d_score, d_score.sum(0)]
    for q, g, mi, vi in zip(params, grads, m, v):        # Adam
        mi += 0.1 * (g - mi)
        vi += 0.01 * (g**2 - vi)
        q -= 0.02 * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.99**step)) + 1e-8)


def accuracy(speed, order=None, n=400):
    test = np.random.default_rng(900)
    labels = np.arange(n) % 4
    clips = make_clips(labels, speed, test)
    if order == "backwards":
        clips = clips[:, ::-1]
    elif order == "shuffled":
        clips = np.stack([clip[test.permutation(FRAMES)] for clip in clips])
    return (forward(clips)[-1].argmax(1) == labels).mean()


speeds = [0.5, 1, 1.5, 2, 2.5, 3, 4, 5]
curve = [accuracy(s) for s in speeds]

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 7.6), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 2.6])
clip = make_clips(np.array([1]), SPEED, np.random.default_rng(3))[0]
axes = top.subplots(1, FRAMES + 1, width_ratios=[1] * FRAMES + [1.8])
for t, ax in enumerate(axes[:-1]):
    ax.imshow(clip[t], vmin=-0.3, vmax=1)
    ax.set_title(f"frame {t + 1}", fontsize=9)
row = clip.sum((0, 2)).argmax()
axes[-1].imshow(clip[:, row], vmin=-0.3, vmax=1, aspect="auto")
axes[-1].set_title("one row over time", fontsize=9)
axes[-1].set_ylabel("time ↓")
for ax in axes:
    ax.set(xticks=[], yticks=[])
    ax.grid(False)

left, right = bottom.subfigures(1, 2, width_ratios=[0.8, 1.2])
cells = left.subplots(FILTERS, FILTER_FRAMES, squeeze=False)
for k, line in zip(np.argsort(V.argmax(1), kind="stable"), cells):
    cube = W[:, k].reshape(FILTER_FRAMES, SIZE, SIZE)
    for ax, picture in zip(line, cube):
        ax.imshow(picture, cmap="RdBu_r", vmin=-abs(cube).max(), vmax=abs(cube).max())
        ax.set(xticks=[], yticks=[])
        ax.grid(False)
    line[0].set_ylabel(NAMES[V[k].argmax()], rotation=0, ha="right", va="center")
left.suptitle("learned filters, frame by frame,\nand the direction they vote for", fontsize=10)
upper, lower = right.subplots(2, 1)
upper.plot(losses)
upper.axhline(np.log(4), color="0.4", ls="--", label="guessing")
upper.set(title="training loss", xlabel="step", ylim=(0, None))
upper.legend()
lower.plot(speeds, curve, "o-", label="accuracy")
lower.axhline(0.25, color="0.4", ls="--", label="guessing")
lower.axvline(SPEED, color="C2", ls=":", label="speed in training")
lower.set(title="accuracy at other speeds", xlabel="speed of the test clips (px per frame)", ylim=(0, 1.03))
lower.legend()

print(f"network           {sum(q.size for q in params)} weights, filters see {FILTER_FRAMES} frame(s)")
print(f"right order       {accuracy(SPEED):.1%}")
print(f"played backwards  {accuracy(SPEED, 'backwards'):.1%}")
print(f"frames shuffled   {accuracy(SPEED, 'shuffled'):.1%}")
print("speed: accuracy   " + ", ".join(f"{s:g}: {a:.0%}" for s, a in zip(speeds, curve)))
plt.show()
