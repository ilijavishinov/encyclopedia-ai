"""Video world model: discover the buttons of a game from its video, then dream the game.

A sprite moves on a 10 x 10 screen. The model sees frames only, never the button
presses. It learns K next-frame predictors ("latent actions") and then plays the
game on its own frames, where small errors add up.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LATENT_ACTIONS = 5     # codebook size K, 1 to 8 (the game has 5 buttons)
TRANSITIONS = 600      # unlabelled pairs (frame, next frame): 150, 300, 600, 1200
DREAM_STEPS = 30
SEED = 4

SIZE, MAX_ROUNDS = 10, 20
BUTTONS = ["stay", "up", "down", "left", "right"]
MOVES = np.array([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]])      # (x, y), y points down
rng = np.random.default_rng(SEED)
rows, cols = np.mgrid[:SIZE, :SIZE]


def render(position):
    """A soft bright sprite on a screen that wraps around at the edges."""
    dx = (cols - position[0] + SIZE / 2) % SIZE - SIZE / 2
    dy = (rows - position[1] + SIZE / 2) % SIZE - SIZE / 2
    return np.exp(-(dx**2 + dy**2) / (2 * 0.75**2))


def record_video(n):
    """Clips of 15 moves; the hidden player changes the button with probability 0.3."""
    before, after, pressed = [], [], []
    while len(before) < n:
        position, button = rng.uniform(0, SIZE, 2), rng.integers(5)
        frame = render(position) + rng.normal(0, 0.02, (SIZE, SIZE))
        for _ in range(15):
            button = rng.integers(5) if rng.random() < 0.3 else button
            position = position + MOVES[button]
            following = render(position) + rng.normal(0, 0.02, (SIZE, SIZE))
            before.append(frame)
            after.append(following)
            pressed.append(button)
            frame = following
    return np.array(before[:n]), np.array(after[:n]), np.array(pressed[:n])


def neighbourhoods(frames):
    """For every pixel its 3 x 3 neighbourhood and a constant: shape (frames, pixels, 10)."""
    shifted = [np.roll(frames, (-dr, -dc), axis=(1, 2)) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
    return np.stack([*shifted, np.ones_like(frames)], axis=-1).reshape(len(frames), -1, 10)


def fit(chosen):
    """One 3 x 3 filter (ridge regression) that predicts the next frame for the chosen transitions."""
    F, y = X[chosen].reshape(-1, 10), Y[chosen].ravel()
    return np.linalg.solve(F.T @ F + 0.5 * np.eye(10), F.T @ y)


def errors(filters):
    """Squared error of every filter on every transition: shape (transitions, filters)."""
    return ((X @ np.array(filters).T - Y[:, :, None])**2).sum(1)


def first_guess():
    """Like k-means++: each new filter is fitted to one transition that the others explain badly."""
    filters = [fit([rng.integers(len(X))])]
    while len(filters) < LATENT_ACTIONS:
        worst = errors(filters).min(1)
        filters.append(fit([rng.choice(len(X), p=worst / worst.sum())]))
    return filters


def dream(frame, filter_):
    return (neighbourhoods(frame[None])[0] @ filter_).reshape(SIZE, SIZE)


# --- discover the latent actions ----------------------------------------
before, after, pressed = record_video(TRANSITIONS)
X, Y = neighbourhoods(before), after.reshape(TRANSITIONS, -1)
filters = min([first_guess() for _ in range(4)], key=lambda f: errors(f).min(1).sum())      # best of 4 starts
code = errors(filters).argmin(1)
for rounds in range(1, MAX_ROUNDS + 1):
    filters = [fit(code == k) if (code == k).any() else filters[k] for k in range(LATENT_ACTIONS)]
    new_code = errors(filters).argmin(1)                # which latent action explains this transition best?
    changed = (new_code != code).sum()
    code = new_code
    if changed == 0:
        break
table = np.array([np.bincount(pressed[code == k], minlength=5) for k in range(LATENT_ACTIONS)])
share = table / table.sum(1, keepdims=True).clip(1)
purity = table.max(1).sum() / TRANSITIONS

# --- play: the dream feeds on its own frames ----------------------------
position, buttons = np.array([4.3, 4.6]), rng.integers(0, 5, DREAM_STEPS)
real, dreamed, one_step = [render(position)], [render(position)], []
for button in buttons:
    filter_ = filters[share[:, button].argmax()]        # the latent action that stands for this button
    position = position + MOVES[button]
    dreamed.append(dream(dreamed[-1], filter_))
    one_step.append(dream(real[-1], filter_))
    real.append(render(position))
drift = [np.sqrt(np.mean((a - b)**2)) for a, b in zip(dreamed[1:], real[1:])]
single = [np.sqrt(np.mean((a - b)**2)) for a, b in zip(one_step, real[1:])]

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9.5, 7.6), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1])
shown = np.unique(np.linspace(0, DREAM_STEPS, 6).round().astype(int))
axes = top.subplots(2, len(shown), squeeze=False)
for column, t in enumerate(shown):
    for axis, frames, name in zip(axes[:, column], (real, dreamed), ("real game", "dream")):
        axis.imshow(frames[t], vmin=0, vmax=1)
        axis.set(title=f"step {t}, peak {frames[t].max():.2f}", xticks=[], yticks=[])
        axis.set_ylabel(name if column == 0 else "", fontsize=11)
        axis.grid(False)
left, right = bottom.subplots(1, 2, width_ratios=[1, 1.3])
left.imshow(share, vmin=0, vmax=1, aspect="auto")
for (k, b), count in np.ndenumerate(table):
    if count:
        left.text(b, k, count, ha="center", va="center", fontsize=9, color="w" if share[k, b] > 0.55 else "k")
left.set(title=f"latent action or hidden button? Purity {purity:.0%}", xticks=range(5), xticklabels=BUTTONS,
         yticks=range(LATENT_ACTIONS), yticklabels=[f"z{k + 1}" for k in range(LATENT_ACTIONS)])
left.grid(False)
steps = range(1, DREAM_STEPS + 1)
right.plot(steps, drift, "C1", label="dream (feeds on its own frames)")
right.plot(steps, single, "C0--", label="one step from the true frame")
right.set(title="error of the generated frame", xlabel="generated step", ylabel="RMS pixel error",
          ylim=(0, None))
right.legend()

print(f"latent actions       {LATENT_ACTIONS}, learned in {rounds} round(s)")
print(f"purity               {purity:.1%}")
print("meaning              " + ", ".join(f"z{k + 1} = {BUTTONS[b]}" for k, b in enumerate(table.argmax(1))))
ten = min(10, DREAM_STEPS)
print(f"sprite peak, step {ten:<3}real {real[ten].max():.2f}, dream {dreamed[ten].max():.2f}")
print(f"error, one step      {np.mean(single):.4f}")
print(f"error, step {DREAM_STEPS:<9}{drift[-1]:.4f}")
plt.show()
