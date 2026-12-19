"""Text-to-image models: from prompt to picture.

Turns noise into small pictures that follow a prompt, with the ideal denoiser
of a tiny picture world. Shows what a text encoder that forgets the word order
does to the result, and what guidance can and cannot repair.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PROMPT = (0, 5)         # (left, right) object = 4 * shape + colour; 0 = red circle, 5 = blue square
TEXT_ENCODER = "words"  # "words" (only a word list) or "sentence" (knows which word belongs where)
WRONG_CAPTIONS = 0.3    # share of training pictures with a caption that has nothing to do with them
GUIDANCE = 1.0
SEED = 0
STEPS, SAMPLES = 24, 300

COLOURS = {"red": (0.75, -0.65, -0.6), "blue": (-0.75, -0.2, 0.75), "green": (-0.75, 0.3, -0.25), "yellow": (0.95, 0.5, -0.8)}
SHAPES = ["circle", "square", "triangle"]
SIZE, BACKGROUND = 12, 0.88
rng = np.random.default_rng(SEED)


def draw_half(thing, dx, dy):
    """One half of a picture: 12 x 12 pixels with one coloured shape (edges smoothed by 3 x 3 subpixels)."""
    c = (np.arange(3 * SIZE) + 0.5) / 3 - SIZE / 2
    x, y = np.meshgrid(c - dx, c - dy)
    mask = [x**2 + y**2 < 15.2, (abs(x) < 3.5) & (abs(y) < 3.5), (abs(y) < 3.6) & (abs(x) < (y + 3.9) * 0.58)][thing // 4]
    mask = mask.reshape(SIZE, 3, SIZE, 3).mean((1, 3))[..., None]
    return BACKGROUND + mask * (np.array(list(COLOURS.values())[thing % 4]) - BACKGROUND)


# the whole training world: 12 things x 4 positions in each half, so 48 x 48 = 2304 pictures
halves = np.array([draw_half(t, dx, dy).ravel() for t in range(12) for dy in (-1, 1) for dx in (-1, 1)])
lengths = (halves**2).sum(1)


def bag(left, right):
    """What is left of a sentence if only the words survive."""
    return sorted([left % 4, right % 4]), sorted([left // 4, right // 4])


def p_caption(encoder):
    """p(prompt | picture) for all 12 x 12 pairs of things, as seen through the text encoder."""
    fits = np.array([[(a, b) == PROMPT if encoder == "sentence" else bag(a, b) == bag(*PROMPT)
                      for b in range(12)] for a in range(12)])
    return (1 - WRONG_CAPTIONS) * fits / fits.sum() + WRONG_CAPTIONS / 144, fits


def denoise(x, sigma, pair_weight):
    """Ideal denoiser: average of all training pictures that explain the noisy one, weighted by the caption."""
    score = (x @ halves.T - lengths / 2) / sigma**2             # (samples, half, 48)
    score = score.reshape(len(x), 2, 12, 4)
    top = score.max(3, keepdims=True)
    score = np.exp(score - top)
    thing = np.log(score.sum(3)) + top[..., 0]                  # log-evidence for each of the 12 things per half
    pair = thing[:, 0, :, None] + thing[:, 1, None, :] + np.log(np.maximum(pair_weight, 1e-300))
    pair = np.exp(pair - pair.max((1, 2), keepdims=True))
    pair /= pair.sum((1, 2), keepdims=True)
    p_thing = np.stack([pair.sum(2), pair.sum(1)], 1)
    p_half = score / score.sum(3, keepdims=True) * p_thing[..., None]
    return p_half.reshape(len(x), 2, 48) @ halves


def generate(noise, pair_weight, w, keep=()):
    """Follow the denoiser from pure noise to a clean picture (Euler steps)."""
    sigmas = np.append(np.geomspace(40, 0.5, STEPS), 0)
    x, kept = noise * sigmas[0], []
    for step, (now, after) in enumerate(zip(sigmas, sigmas[1:])):
        guess = denoise(x, now, pair_weight)
        if w != 1:
            free = denoise(x, now, np.ones((12, 12)))           # the same without a prompt
            guess = free + w * (guess - free)                   # classifier-free guidance
        if step in keep:
            kept.append((x / np.hypot(1, now), guess))
        x = guess + after / now * (x - guess)
    return x, kept


def judge(x):
    """Which things are in the finished pictures? 2 = as asked, 1 = right words but wrong arrangement, 0 = else."""
    left, right = (x @ halves.T - lengths / 2).argmax(2).T // 4
    return np.array([2 if (a, b) == PROMPT else 1 if bag(a, b) == bag(*PROMPT) else 0 for a, b in zip(left, right)])


# --- compute ----------------------------------------------------------------
noise = rng.normal(size=(SAMPLES, 2, halves.shape[1]))
weights, fits = p_caption(TEXT_ENCODER)
pictures, snapshots = generate(noise, weights, GUIDANCE, keep=(0, 11, 14, 17))
result = judge(pictures)
guidance = [0, 1, 2, 3, 5, 8]
curves = {e: [np.mean(judge(generate(noise[:120], p_caption(e)[0], w)[0]) == 2) for w in guidance] for e in ("sentence", "words")}

# --- draw ---------------------------------------------------------------------


def show(ax, x, title="", **style):
    both = x.reshape(2, SIZE, SIZE, 3).transpose(1, 0, 2, 3).reshape(SIZE, 2 * SIZE, 3)
    ax.imshow(np.clip((both + 1) / 2, 0, 1))
    ax.set(xticks=[], yticks=[])
    ax.set_title(title, fontsize=9, **style)
    ax.grid(False)


fig = plt.figure(figsize=(9, 8), layout="constrained")
top, middle, bottom = fig.subfigures(3, 1, height_ratios=[1.25, 1.15, 1.3])
axes = top.subplots(2, 4)
for k, (noisy, guess) in enumerate(snapshots):
    show(axes[0, k], noisy[0] * 0.6, f"noisy picture, step {(0, 11, 14, 17)[k]}")
    show(axes[1, k], guess[0], "the denoiser's guess")
axes = middle.subplots(2, 4).ravel()
for k, ax in enumerate(axes):
    show(ax, pictures[k], "right" if result[k] == 2 else "wrong", color="C5" if result[k] == 2 else "C7")
things = [f"{list(COLOURS)[t % 4]} {SHAPES[t // 4]}" for t in PROMPT]
middle.suptitle(f'"a {things[0]} to the left of a {things[1]}": eight finished pictures', fontsize=11)
ax = bottom.subplots()
for name, curve in curves.items():
    ax.plot(guidance, curve, "o-", label=f"text encoder passes on the {name}")
ax.axvline(GUIDANCE, color="0.5", ls="--", label="chosen guidance")
ax.set(xlabel="guidance weight w", ylabel="share of pictures exactly as asked", ylim=(0, 1.05))
ax.legend(loc="center right")

print(f"prompt                             a {things[0]} to the left of a {things[1]}")
print(f"arrangements that fit              {fits.sum()}  (text encoder: {TEXT_ENCODER})")
print(f"exactly as asked                   {np.mean(result == 2):.0%}")
print(f"right words, wrong arrangement     {np.mean(result == 1):.0%}")
print(f"something else                     {np.mean(result == 0):.0%}")
print(f"expected without guidance          {weights[PROMPT]:.0%}")
plt.show()
