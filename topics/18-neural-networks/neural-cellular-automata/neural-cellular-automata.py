"""Neural cellular automata: train one tiny rule, shared by all cells, that grows a picture.

Every cell holds a few numbers, senses its neighbours and applies the same small
network. The rule is trained by backpropagation through 20 to 30 ticks so that a
heart grows from one seed. Then half of the heart is cut away. The page shows
bigger automata that were trained for longer; this one needs about 10 seconds.
In so short a training, practising on wounds ("regenerate") helps only a little:
over 5 seeds the error after a disc of radius 2 was erased ended at 0.125 instead
of 0.145, and after cutting off half there was no clear difference.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (the last three are the same as on the page) ----------------
TRAINING = "regenerate"      # "grow": always from the seed; "persist": also from grown states;
#                              "regenerate": also from wounded states
TRAINING_STEPS = 500
UPDATE_PROBABILITY = 0.5     # used after training, 0.1 to 1 (training always uses 0.5)
COMPASS = 0                  # turn the cells' sense of direction after training (degrees), try 90
ERASER = 0                   # 0 cuts off the right half, otherwise the radius of an erased disc
SEED = 2

GRID, CHANNELS, HIDDEN, BATCH, POOL, LEARNING_RATE = 11, 10, 32, 6, 64, 5e-3
HEART = [".oo.oo.", "ooooooo", "ooooooo", ".ooooo.", "..ooo..", "...o..."]
rng = np.random.default_rng(SEED)
target = np.zeros((GRID, GRID, 4), np.float32)                     # red, green, blue, alive
for i, row in enumerate(HEART):
    for j, symbol in enumerate(row):
        if symbol == "o":
            target[i + 3, j + 2] = (0.9, 0.2, 0.3, 1)
seed_state = np.zeros((GRID, GRID, CHANNELS), np.float32)
seed_state[GRID // 2, GRID // 2, 3:] = 1                           # one living cell
rows, cols = np.mgrid[:GRID, :GRID]


def slopes(s):
    """Sobel filters: how each channel changes from left to right and from top to bottom."""
    p = np.pad(s, ((0, 0), (1, 1), (1, 1), (0, 0)))
    smooth_rows = p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]
    smooth_cols = p[:, :, :-2] + 2 * p[:, :, 1:-1] + p[:, :, 2:]
    gx = (smooth_rows[:, :, 2:] - smooth_rows[:, :, :-2]) / 8
    gy = (smooth_cols[:, 2:] - smooth_cols[:, :-2]) / 8
    return gx, gy


def alive(s):
    """A cell lives if it or one of its eight neighbours has an alive signal above 0.1."""
    a = np.pad(s[..., 3], ((0, 0), (1, 1), (1, 1)))
    windows = np.lib.stride_tricks.sliding_window_view(a, (3, 3), axis=(1, 2))
    return (windows.max((3, 4)) > 0.1)[..., None]


def tick(s, probability=0.5, compass=0.0):
    """One update of all cells. Also returns what backpropagation needs."""
    gx, gy = slopes(s)
    c, d = np.cos(np.radians(compass)), np.sin(np.radians(compass))
    seen = np.concatenate([s, c * gx + d * gy, c * gy - d * gx], axis=-1, dtype=np.float32)
    h = np.maximum(seen @ W1 + b, 0)
    awake = (rng.random(s.shape[:3]) < probability)[..., None]     # no global clock
    new = s + (h @ W2) * awake
    keep = alive(s) & alive(new)
    return new * keep, (seen, h, awake, keep)


def gradients(s, n):
    """Run n ticks, compare with the target, send the error back through all ticks."""
    tape = []
    for _ in range(n):
        s, notes = tick(s)
        tape.append(notes)
    error, back, grads = s[..., :4] - target, np.zeros_like(s), [np.zeros_like(p) for p in params]
    back[..., :4] = 2 * error / error.size
    for seen, h, awake, keep in reversed(tape):
        back = back * keep
        db = (back * awake).reshape(-1, CHANNELS)
        dh = (db @ W2.T) * (h.reshape(-1, HIDDEN) > 0)
        grads[0] += seen.reshape(-1, 3 * CHANNELS).T @ dh
        grads[1] += dh.sum(0)
        grads[2] += h.reshape(-1, HIDDEN).T @ db
        d_state, d_gx, d_gy = np.split((dh @ W1.T).reshape(*s.shape[:3], -1), 3, axis=-1)
        back = back + d_state - slopes(d_gx)[0] - slopes(d_gy)[1]  # the filters are antisymmetric
    return s, (error**2).mean(), grads


# --- train with Adam ----------------------------------------------------
W1 = rng.normal(0, np.sqrt(2 / (3 * CHANNELS)), (3 * CHANNELS, HIDDEN)).astype(np.float32)
b, W2 = np.zeros(HIDDEN, np.float32), np.zeros((HIDDEN, CHANNELS), np.float32)    # at first: do nothing
params = [W1, b, W2]
m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
pool, losses = np.repeat(seed_state[None], POOL, 0), []
for step in range(1, TRAINING_STEPS + 1):
    pick = rng.choice(POOL, BATCH, replace=False)
    pick = pick[np.argsort(-((pool[pick][..., :4] - target)**2).mean((1, 2, 3)))]
    batch = pool[pick]
    batch[0] = seed_state                                          # replace the worst one by a fresh seed
    if TRAINING == "regenerate":
        y, x = rng.uniform(GRID / 4, 3 * GRID / 4, 2)
        batch[-1][np.hypot(rows - y, cols - x) < rng.uniform(1, 2.5)] = 0
    batch, loss, grads = gradients(batch, rng.integers(20, 31))
    losses.append(loss)
    if TRAINING != "grow":
        pool[pick] = batch
    rate = LEARNING_RATE * (1 if step < 0.6 * TRAINING_STEPS else 0.3)
    for p, g, mi, vi in zip(params, grads, m, v):
        g = g / (np.linalg.norm(g) + 1e-8)                         # keeps long unrolled runs stable
        mi += 0.1 * (g - mi)
        vi += 0.001 * (g**2 - vi)
        p -= rate * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)

# --- grow, cut, watch ---------------------------------------------------
wanted = np.rot90(target, -round(COMPASS / 90))                    # exact for quarter turns
state, errors, pictures = seed_state[None].copy(), [], {}
for t in range(241):
    if t == 100:
        before = errors[-1]
        state[0][cols > GRID // 2 if ERASER == 0 else np.hypot(rows - 5, cols - 5) < ERASER] = 0
    if t in (0, 10, 20, 30, 99, 100, 110, 120, 160, 240):
        pictures[t] = state[0, ..., :4].copy()
    errors.append(np.sqrt(((state[0, ..., :4] - wanted)**2).mean()))
    state, _ = tick(state, UPDATE_PROBABILITY, COMPASS)

fig, ax = plt.subplots(3, 5, figsize=(9, 8), height_ratios=[1, 1, 1.1], layout="constrained")
for a, (t, picture) in zip(ax[:2].flat, pictures.items()):
    a.imshow(np.clip(1 - np.clip(picture[..., 3:], 0, 1) + picture[..., :3], 0, 1))
    a.set(title=f"tick {t}" + (" (cut)" if t == 100 else ""), xticks=[], yticks=[])
    a.grid(False)
grid = ax[2, 0].get_gridspec()
for a in ax[2]:
    a.remove()
left, right = fig.add_subplot(grid[2, :2]), fig.add_subplot(grid[2, 2:])
left.semilogy(losses, color="C4")
left.set(title=f"training loss ({TRAINING})", xlabel="training step")
right.plot(errors, color="C0", lw=2)
right.axvline(100, color="0.5", ls="--")
right.set(title="difference from the wanted picture", xlabel="tick", ylim=(0, None))

print(f"weights            {sum(p.size for p in params):,}")
print(f"training loss      {losses[0]:.3f} -> {np.mean(losses[-40:]):.4f}")
print(f"difference         seed {errors[0]:.3f}, tick 30 {errors[30]:.3f}, tick 99 {before:.3f}")
print("after the cut      " + ", ".join(f"tick {t} {errors[t]:.3f}" for t in (100, 160, 240)))
plt.show()
