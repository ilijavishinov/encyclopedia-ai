"""Video generation: why all frames have to be denoised together.

The films show a ball on a screen with a single row of pixels. The exact denoiser for
this world is restricted to a few neighbouring frames (or the whole clip) and used to
generate films from noise.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SEES = 23                   # frames before and after that each frame can use: 0 = image model, 23 = whole clip
SAME_NOISE = False          # True: every frame starts from the same noise
SECONDS = 5                 # length of a real clip, for the cost estimate
WIDTH, HEIGHT = 1280, 720   # and its size in pixels
STEPS = 16
TESTS = 30                  # films per setting in the comparison
SEED = 1

PIXELS, FRAMES = 40, 24
SIZES = [1.3, 2.6]                          # two kinds of ball
SPEEDS = np.arange(-2.5, 2.6, 0.5)          # pixels per frame
rng = np.random.default_rng(SEED)

# --- the world: every film with constant speed and bounces ----------------
spots = 2 * (PIXELS - 5)                    # ball positions in steps of half a pixel
places = 2 + np.arange(spots) / 2
looks = np.array([np.exp(-(np.arange(PIXELS) - p) ** 2 / (2 * s * s)) for s in SIZES for p in places])
films = []                                  # each film: index into looks for every frame
for kind in range(len(SIZES)):
    for speed in SPEEDS:
        for start in range(spots):
            p, v, path = start, 2 * speed, []
            for _ in range(FRAMES):
                path.append(kind * spots + int(round(p)))
                p += v
                if p < 0 or p > spots - 1:
                    p, v = (-p if p < 0 else 2 * (spots - 1) - p), -v
            films.append(path)
films = np.array(films)                     # films x frames


def denoise(z, sigma, sees):
    """Average over all films, weighted by how well they fit the noisy frames within reach."""
    distance = (z ** 2).sum(1)[:, None] - 2 * z @ looks.T + (looks ** 2).sum(1)
    fit = -distance / (2 * (sigma ** 2 + 0.02 ** 2))             # frames x looks
    total = np.cumsum(np.vstack([np.zeros(len(films)), fit[np.arange(FRAMES), films].T]), axis=0)
    clean = np.empty_like(z)
    for f in range(FRAMES):
        score = total[min(FRAMES, f + sees + 1)] - total[max(0, f - sees)]
        weight = np.exp(score - score.max())
        clean[f] = np.bincount(films[:, f], weight / weight.sum(), len(looks)) @ looks
    return clean


def generate(sees, same_noise):
    s = np.linspace(15 ** 0.2, 0.05 ** 0.2, STEPS) ** 5
    z = s[0] * rng.normal(size=(1 if same_noise else FRAMES, PIXELS)) * np.ones((FRAMES, 1))
    history = [z]
    for now, nxt in zip(s, np.append(s[1:], 0)):
        clean = denoise(z, now, sees)
        z = clean + nxt / now * (z - clean)
        history.append(z)
    return history


def track(film):
    """Position of the ball in every frame."""
    w = np.maximum(film, 0) ** 2
    return (w @ np.arange(PIXELS)) / w.sum(1)


def jerkiness(film):
    return np.abs(np.diff(track(film), n=2)).mean()


def motion(film):
    return np.abs(np.diff(track(film))).mean()


# --- compute ------------------------------------------------------------
runs = [generate(SEES, SAME_NOISE) for _ in range(3)]
views = sorted({0, 1, 3, 6, 23, SEES})
table = {}
for sees in views:
    made = [generate(sees, SAME_NOISE)[-1] for _ in range(TESTS)]
    table[sees] = np.mean([jerkiness(m) for m in made]), np.mean([motion(m) for m in made])
real = np.mean([jerkiness(looks[films[i]]) for i in rng.integers(len(films), size=300)])

per_frame = (WIDTH // 16) * (HEIGHT // 16)  # tokens: 4x8x8 autoencoder, then 2x2 patches
frames = SECONDS * 24 // 4
tokens = per_frame * frames
full, factorised = tokens ** 2, tokens * (per_frame + frames)

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 7), layout="constrained")
top, low = fig.subfigures(2, 1, height_ratios=[1.3, 1])
axes = top.subplots(1, 5)
panels = [("a training film", looks[films[rng.integers(len(films))]]), ("generated 1:\nhalf denoised", runs[0][STEPS // 2])]
panels += [(f"generated {i + 1}", run[-1]) for i, run in enumerate(runs)]
for ax, (title, film) in zip(axes, panels):
    ax.imshow(film, cmap="Blues", aspect="auto", vmin=0, vmax=max(1, film.max()))
    ax.set(title=title, xlabel="pixel", yticks=[])
    ax.grid(False)
axes[0].set_ylabel("frame (time runs down)")
left, right = low.subplots(1, 2)
for i, run in enumerate(runs):
    left.plot(range(1, FRAMES + 1), track(run[-1]), "o-", ms=3, color=f"C{i}", label=f"generated {i + 1}")
left.set(title="path of the ball", xlabel="frame", ylabel="pixel", ylim=(0, PIXELS - 1))
left.legend()
right.bar([str(v) if v < 23 else "all" for v in views], [table[v][0] for v in views],
          color=["C1" if v == SEES else "C0" for v in views])
right.axhline(real, color="k", ls=":", label="real films")
right.set(title="jerkiness", xlabel="frames seen before and after", ylabel="pixels")
right.legend()

print(f"{len(films)} possible films; each setting tested with {TESTS} generated films")
print("frames seen   jerkiness   movement per frame")
for v in views:
    print(f"{v if v < 23 else 'all':>11} {table[v][0]:>11.2f} {table[v][1]:>20.2f}")
print(f" real films {real:>11.2f}")
print(f"{SECONDS} s at {WIDTH}x{HEIGHT}: {tokens:,} tokens, full attention {full:.1e} pairs, "
      f"space-then-time {factorised:.1e} ({full / factorised:.0f}x fewer)")
plt.show()
