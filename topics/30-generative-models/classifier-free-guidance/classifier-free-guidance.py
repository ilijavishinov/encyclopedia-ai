"""Classifier-free guidance: fidelity up, variety down.

Samples from a slightly blurry diffusion model of two classes of 2-D blobs and
measures what guidance does: no guidance, classifier-free guidance, guidance in a
limited noise interval, and autoguidance with a weaker model.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
W = 4.0             # guidance weight (1 = off)
REFERENCE = "cfg"   # cfg = move away from "no prompt"; auto = away from a weaker model with the same prompt
SIGMA_HIGH = 1e9    # use guidance only below this noise level ...
SIGMA_LOW = 0.0     # ... and above this one
BLUR = 0.14         # model imperfection: every blob looks this much wider than it is
SEED = 1

class_a = np.array([[-1.55, 0.85], [-1.65, -0.35], [-0.95, -1.15], [-0.45, 0.45], [0.2, -0.45]])
class_b = -class_a
everything = np.r_[class_a, class_b]
WIDTH = 0.10        # true width of a blob
good = np.hypot(WIDTH, BLUR)                                         # what the model believes the width is
weak = np.hypot(WIDTH, (3.0 if REFERENCE == "auto" else 1.8) * BLUR)   # the reference model is blurrier
reference_centers = class_a if REFERENCE == "auto" else everything
levels = np.r_[np.linspace(30 ** (1 / 7), 0.02 ** (1 / 7), 28) ** 7, 0.0]


def denoise(x, sigma, centers, width):
    """Exact E[clean | noisy x] for a mixture of round blobs."""
    v = width**2 + sigma**2
    d2 = ((x[:, None] - centers) ** 2).sum(-1)
    share = np.exp((d2.min(1, keepdims=True) - d2) / (2 * v))
    share /= share.sum(1, keepdims=True)
    return (width**2 * x + sigma**2 * share @ centers) / v


def guided(x, sigma, w):
    with_prompt = denoise(x, sigma, class_a, good)
    reference = denoise(x, sigma, reference_centers, weak)
    difference = with_prompt - reference
    if not SIGMA_LOW < sigma < SIGMA_HIGH:
        w = 1
    return reference + w * difference, np.hypot(*difference.T).mean()


def sample(w, n, rng):
    """DPM-Solver++ 2M. Returns the path of every point and the size of the guidance difference."""
    x = rng.normal(size=(n, 2)) * levels[0]
    path, sizes, before, h_before = [x], [], None, None
    for s, q in zip(levels, levels[1:]):
        guess, size = guided(x, s, w)
        sizes.append(size)
        better = guess
        if q > 0:
            h = np.log(s / q)
            if before is not None:
                better = guess + h / (2 * h_before) * (guess - before)
            h_before = h
        before = guess
        x = better + q / s * (x - better)
        path.append(x)
    return np.array(path), np.array(sizes)


def judge(points):
    """Fidelity: share of points inside a class-A circle. Variety: how evenly the five blobs are used."""
    d = np.sqrt(((points[:, None] - class_a) ** 2).sum(-1))
    share = np.bincount(d.argmin(1), minlength=5) / len(points)
    return np.mean(d.min(1) < 3 * WIDTH), variety(share), share


def variety(share):
    share = share[share > 0]
    return np.exp(-share @ np.log(share)) / 5


def textbook_target(w):
    """Share per blob of p(x | A)^w p(x)^(1 - w), computed on a grid."""
    g = np.stack(np.meshgrid(np.arange(-2.6, 2.6, 0.04), np.arange(-2.2, 2.2, 0.04)), -1).reshape(-1, 2)

    def log_density(centers, width):
        d2 = ((g[:, None] - centers) ** 2).sum(-1)
        return np.logaddexp.reduce(-d2 / (2 * width**2), axis=1) - np.log(len(centers) * width**2)

    log_p = w * log_density(class_a, good) + (1 - w) * log_density(reference_centers, weak)
    p = np.exp(log_p - log_p.max())
    nearest = ((g[:, None] - class_a) ** 2).sum(-1).argmin(1)
    return np.bincount(nearest, weights=p, minlength=5) / p.sum()


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
path, sizes = sample(W, 1000, rng)
fidelity, spread, share = judge(path[-1])
target = textbook_target(W)
weights = np.array([1, 1.5, 2, 3, 4, 5, 6, 8, 10])
curve = np.array([judge(sample(w, 1000, rng)[0][-1])[:2] for w in weights])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["points", "points"], ["trade", "size"]], figsize=(9, 8), height_ratios=[1.6, 1],
                             layout="constrained")
shown = path / np.sqrt(1 + levels**2)[:, None, None]
ax["points"].plot(shown[:, :40, 0], shown[:, :40, 1], color="C2", lw=0.7, alpha=0.4)
ax["points"].scatter(*path[-1, :500].T, s=8, color="C2", alpha=0.6, label="samples")
for centers, color, name in [(class_a, "C0", "class A (the prompt)"), (class_b, "C1", "class B")]:
    for i, c in enumerate(centers):
        ax["points"].add_patch(plt.Circle(c, 3 * WIDTH, fill=False, color=color, lw=1.8, label=name if i == 0 else None))
for c, s in zip(class_a, share):
    ax["points"].text(c[0], c[1] + 0.36, f"{s:.0%}", ha="center", weight="bold")
ax["points"].set(title=f"w = {W}, reference: {REFERENCE} (20% per blob would be right)", xlim=(-3.4, 3.4),
                 ylim=(-1.9, 1.7), aspect="equal")
ax["points"].legend(loc="upper right")
ax["trade"].plot(weights, 100 * curve[:, 0], "o-", color="C0", label="fidelity")
ax["trade"].plot(weights, 100 * curve[:, 1], "o-", color="C4", label="variety")
ax["trade"].axvline(W, color="k", ls=":")
ax["trade"].set(xlabel="guidance weight w", ylabel="%", ylim=(0, 105))
ax["trade"].legend(loc="lower left")
ax["size"].semilogx(levels[:-1], sizes, color="C6", label="average size")
low, high = max(SIGMA_LOW, levels[-2]), min(SIGMA_HIGH, levels[0])
ax["size"].axvspan(low, high, color="C2", alpha=0.15, label="guidance on")
ax["size"].set(title="the difference that w multiplies", xlabel="noise level σ", ylim=(0, None))
ax["size"].legend(loc="upper left")

print(f"w = {W}, reference {REFERENCE}, guidance for noise between {SIGMA_LOW} and {SIGMA_HIGH:g}, model blur {BLUR}")
print(f"fidelity (samples on class A)    {fidelity:.1%}")
print(f"variety (100% = all five blobs)  {spread:.0%}   shares {np.round(100 * share).astype(int)}")
print(f"variety of the textbook target   {variety(target):.0%}   shares {np.round(100 * target).astype(int)}")
plt.show()
