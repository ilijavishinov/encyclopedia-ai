"""Latent diffusion: denoise a small code instead of a picture.

Compresses little 16 x 16 sunsets with a linear autoencoder (PCA), runs diffusion
on the codes with the exact denoiser, and decodes the result once at the end.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LATENT_SIZE = 16   # numbers per picture (1 ... 48)
PROMPT = "any"     # any, left (sun on the left), right, high (high hills)
SCALE = 1.0        # scale factor relative to the right one (0.03 ... 30)
STEPS = 30         # denoising steps
SEED = 4

S, D, TEXTURE = 16, 256, 0.05
rng = np.random.default_rng(SEED)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def sunsets(n):
    """A picture is 256 pixels, but six random numbers describe it. Pixel noise plays the role of texture."""
    x, y, r = rng.uniform(2, 13, n), rng.uniform(2, 8, n), rng.uniform(1.5, 2.8, n)
    height, wave, phase = rng.uniform(8.5, 12.5, n), rng.uniform(0, 2, n), rng.uniform(0, 2 * np.pi, n)
    row, col = np.mgrid[:S, :S]
    row, col = row.ravel()[:, None], col.ravel()[:, None]
    sun = 0.6 * sigmoid((r - np.hypot(col - x, row - y)) / 0.5)
    ground = sigmoid((row - height - wave * np.sin(2 * np.pi * col / S + phase)) / 0.5)
    pixels = (1 - ground) * (0.3 + 0.02 * row + sun) + 0.05 * ground
    return pixels.T + rng.normal(0, TEXTURE, (n, D)), {"x": x, "height": height}


# --- stage 1: the autoencoder, here simply the main directions of variation ---
train, info = sunsets(600)
mean = train.mean(0)
directions = np.linalg.svd(train - mean, full_matrices=False)[2]


def encode(pictures, k):
    return (pictures - mean) @ directions[:k].T


def decode(latents):
    return mean + latents @ directions[:latents.shape[1]]


# --- stage 2: diffusion on the latents -----------------------------------
signal = np.r_[1.0, np.cumprod(1 - np.linspace(1e-4, 0.02, 1000))]   # DDPM schedule: share of signal at t = 0 ... 1000
fits_prompt = {"any": np.ones(600, bool), "left": info["x"] < 5.5, "right": info["x"] > 9.5,
               "high": info["height"] < 9.8}[PROMPT]


def denoise(z, t, latents):
    """Exact E[clean latent | noisy latent]: training latents weighted by how well they explain z."""
    d2 = ((z[:, None] - np.sqrt(signal[t]) * latents) ** 2).sum(-1)
    share = np.exp((d2.min(1, keepdims=True) - d2) / (2 * (1 - signal[t])))
    return share / share.sum(1, keepdims=True) @ latents


def generate(n, k, steps, scale):
    codes = encode(train, k)
    s = scale / np.sqrt(np.mean(codes**2))            # one number that makes the latents unit size
    latents = s * codes[fits_prompt]
    z = rng.normal(size=(n, k))
    path = [z]
    times = np.round(1000 * (1 - np.arange(steps + 1) / steps)).astype(int)
    for t, u in zip(times, times[1:]):                # DDIM steps
        clean = denoise(z, t, latents)
        noise = (z - np.sqrt(signal[t]) * clean) / np.sqrt(1 - signal[t])
        z = np.sqrt(signal[u]) * clean + np.sqrt(1 - signal[u]) * noise
        path.append(z)
    return np.array(path), latents, decode(z / s)


# --- compute ------------------------------------------------------------
path, latents, pictures = generate(6, LATENT_SIZE, STEPS, SCALE)
many = generate(60, LATENT_SIZE, STEPS, SCALE)[2]
nearest = np.sqrt(((many[:, None] - train) ** 2).mean(-1)).min(1).mean()
test, _ = sunsets(150)
sizes = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48]
rebuild = [np.mean(np.sqrt(((decode(encode(test, k)) - test) ** 2).mean(1))) for k in sizes]
own = np.mean(np.sqrt(((decode(encode(test, LATENT_SIZE)) - test) ** 2).mean(1)))

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 9), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[3, 1.7])
shown = train[fits_prompt][::7][:6]
side = int(np.ceil(np.sqrt(LATENT_SIZE)))
tiles = np.full((6, side * side), np.nan)
tiles[:, :LATENT_SIZE] = path[-1]
rows = [("training pictures", shown.reshape(-1, S, S), dict(cmap="inferno", vmin=0, vmax=1)),
        ("encoded + decoded", decode(encode(shown, LATENT_SIZE)).reshape(-1, S, S), dict(cmap="inferno", vmin=0, vmax=1)),
        ("denoised latents", tiles.reshape(-1, side, side), dict(cmap="RdBu_r", vmin=-2.5, vmax=2.5)),
        ("decoded latents", pictures.reshape(-1, S, S), dict(cmap="inferno", vmin=0, vmax=1))]
for line, (name, images, style) in zip(top.subplots(4, 6), rows):
    for ax, image in zip(line, images):
        ax.imshow(image, **style)
        ax.set(xticks=[], yticks=[])
        ax.grid(False)
    line[0].set_ylabel(name)

left, right = bottom.subplots(1, 2)
second = min(1, LATENT_SIZE - 1)
left.scatter(latents[:, 0], latents[:, second], s=6, alpha=0.4, label="training latents")
left.plot(path[:, :, 0], path[:, :, second], color="C1", lw=1)
left.plot(path[-1, :, 0], path[-1, :, second], "o", color="C1", label="six latents, denoised")
left.set(title="diffusion in the latent space", xlabel="latent number 1", ylabel="latent number 2")
left.margins(y=0.2)
left.legend(loc="upper right")
right.plot(sizes, rebuild, "o-", color="C2", ms=4, label="new pictures")
right.axhline(TEXTURE, color="0.4", ls="--", label="texture noise")
right.plot(LATENT_SIZE, own, "o", color="C1", ms=9, label="your choice")
right.set(title="rebuild error of the autoencoder", xlabel="latent size", ylabel="RMS error", xscale="log",
          xticks=[1, 2, 4, 8, 16, 32], xticklabels=[1, 2, 4, 8, 16, 32], ylim=(0, None))
right.legend()

print(f"compression                                  {D} -> {LATENT_SIZE} numbers ({D / LATENT_SIZE:.0f}x)")
print(f"rebuild error (RMS)                          {own:.3f}")
print(f"generated pictures: distance to nearest real {nearest:.3f}")
print(f"multiplications per denoising step           pixels {600 * D:,}, latents {600 * LATENT_SIZE:,}")
print("Stable Diffusion: 512 x 512 x 3 pixels -> 64 x 64 x 4 latents,", 512 * 512 * 3 // (64 * 64 * 4), "times smaller")
plt.show()
