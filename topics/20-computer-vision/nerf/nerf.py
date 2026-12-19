"""NeRF in Flatland: learn a scene from photos alone.

A tiny neural network stores density and colour at every point of a 2-D world. It is trained by
rendering rays through the "fog" and comparing them with 1-D photos taken from a circle of cameras.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PHOTOS = 16        # number of training photos, 3 to 32
FREQUENCIES = 4    # encoding frequencies L, 0 to 8
SAMPLES = 32       # samples per ray, 6 to 48
NEW_ANGLE = 79     # camera angle of the new view, in degrees
PIXEL = 18         # pixel of the new view whose ray is shown, 0 to 47
STEPS = 500
SEED = 1

HIDDEN, RAYS, PIXELS = 40, 64, 48
NEAR, FAR, RADIUS, HALF_VIEW = 0.9, 2.7, 1.8, 0.46
rng = np.random.default_rng(SEED)


def world(x, y):
    """True density and colour: a red disc, a blue square and a green bar on white."""
    density, colour = np.zeros(x.shape), np.ones(x.shape + (3,))
    for inside, rgb in [((x + 0.36)**2 + (y - 0.32)**2 < 0.27**2, (0.93, 0.35, 0.2)),
                        ((abs(x - 0.38) < 0.22) & (abs(y - 0.3) < 0.22), (0.15, 0.45, 0.9)),
                        ((abs(y + 0.42) < 0.1) & (abs(x) < 0.5), (0.1, 0.65, 0.4))]:
        density[inside], colour[inside] = 30, rgb
    return density, colour


def photo_rays(angle):
    """One ray per pixel: start point and direction."""
    pixel = (np.arange(PIXELS) + 0.5) / PIXELS * 2 - 1
    d = angle + np.pi + np.arctan(pixel * np.tan(HALF_VIEW))
    start = RADIUS * np.array([np.cos(angle), np.sin(angle)])
    return np.c_[np.tile(start, (PIXELS, 1)), np.cos(d), np.sin(d)]


def points_on(rays, n, jitter=False):
    t = NEAR + (np.arange(n) + (rng.random((len(rays), n)) if jitter else 0.5)) * (FAR - NEAR) / n
    t = np.broadcast_to(t, (len(rays), n))
    return rays[:, None, 0] + t * rays[:, None, 2], rays[:, None, 1] + t * rays[:, None, 3]


def blend(density, colour):
    """Volume rendering: weights of the samples and the colour of each ray."""
    stopped = 1 - np.exp(-density * (FAR - NEAR) / density.shape[1])
    after = np.cumprod(1 - stopped, axis=1)              # light left after each sample
    before = np.c_[np.ones(len(after)), after[:, :-1]]   # light arriving at each sample
    weights = before * stopped
    return (weights[..., None] * colour).sum(1) + after[:, -1:], weights, before, after


def true_photo(rays):
    return blend(*world(*points_on(rays, 200)))[0]


def encode(x, y):
    """Coordinates plus sines and cosines of doubling frequency."""
    features = [x, y]
    for k in range(FREQUENCIES):
        f = np.pi / 2 * 2**k
        features += [np.sin(f * x), np.cos(f * x), np.sin(f * y), np.cos(f * y)]
    return np.stack(features, -1).reshape(-1, 2 + 4 * FREQUENCIES)


sizes = [2 + 4 * FREQUENCIES, HIDDEN, HIDDEN, 4]
W = [rng.normal(0, np.sqrt(2 / a) * g, (a, b)) for a, b, g in zip(sizes, sizes[1:], (1, 1, 0.5))]
B = [np.zeros(b) for b in sizes[1:]]


def network(x, y):
    """Density and colour at each point, plus the layer values needed for backpropagation."""
    layers = [encode(x, y)]
    for i in range(3):
        z = layers[-1] @ W[i] + B[i]
        layers.append(np.maximum(z, 0) if i < 2 else z)
    out = layers[-1].reshape(x.shape + (4,))
    return 10 * np.logaddexp(0, out[..., 0]), 1 / (1 + np.exp(-out[..., 1:])), layers


def gradients(x, y, target):
    density, colour, layers = network(x, y)
    pixel, weights, _, after = blend(density, colour)
    slope = 2 * (pixel - target) / target.size           # d loss / d pixel colour
    # more density at sample i: more of colour i, less of everything behind it (incl. the white background)
    behind = np.cumsum((weights[..., None] * colour)[:, ::-1], 1)[:, ::-1]
    behind = np.concatenate([behind[:, 1:], np.zeros_like(behind[:, :1])], 1) + after[:, -1, None, None]
    d_density = ((after[..., None] * colour - behind) * slope[:, None]).sum(-1) * (FAR - NEAR) / x.shape[1]
    d_out = np.empty(x.shape + (4,))
    d_out[..., 0] = d_density * 10 * (1 - np.exp(-density / 10))   # slope of 10 * softplus
    d_out[..., 1:] = slope[:, None] * weights[..., None] * colour * (1 - colour)
    delta, grads = d_out.reshape(-1, 4), []
    for i in reversed(range(3)):
        grads[:0] = [layers[i].T @ delta, delta.sum(0)]
        delta = (delta @ W[i].T) * (layers[i] > 0)
    return grads


def psnr(rays, target):
    return -10 * np.log10(np.mean((blend(*network(*points_on(rays, 48))[:2])[0] - target)**2))


# --- train with Adam ----------------------------------------------------
train_rays = np.concatenate([photo_rays(2 * np.pi * c / PHOTOS) for c in range(PHOTOS)])
test_rays = np.concatenate([photo_rays(2 * np.pi * (c + 0.37) / 8) for c in range(8)])
train_colours, test_colours = true_photo(train_rays), true_photo(test_rays)
params = [p for pair in zip(W, B) for p in pair]
m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
history = []
for step in range(1, STEPS + 1):
    batch = rng.integers(0, len(train_rays), RAYS)
    grads = gradients(*points_on(train_rays[batch], SAMPLES, jitter=True), train_colours[batch])
    rate = 0.008 * max(0.1, 1 - step / STEPS)
    for p, g, mi, vi in zip(params, grads, m, v):
        mi += 0.1 * (g - mi)
        vi += 0.001 * (g**2 - vi)
        p -= rate * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)
    if step % 25 == 0:
        history.append((step, psnr(train_rays, train_colours), psnr(test_rays, test_colours)))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["world", "learned"], ["strip", "strip"], ["ray", "psnr"]], figsize=(9, 8.6),
                             height_ratios=[4, 0.8, 2.6], layout="constrained")
g = np.linspace(-1, 1, 160)
gx, gy = np.meshgrid(g, g)
density, colour, _ = network(gx, gy)
opacity = 1 - np.exp(-0.15 * density)[..., None]
angles = 2 * np.pi * np.arange(PHOTOS) / PHOTOS
ax["world"].imshow(world(gx, gy)[1], origin="lower", extent=(-1, 1, -1, 1))
ax["world"].plot(RADIUS * np.cos(angles), RADIUS * np.sin(angles), "o", color="0.4", label="training photos")
new = photo_rays(np.radians(NEW_ANGLE))
x, y, dx, dy = new[PIXEL]
ax["world"].plot([x, x + FAR * dx], [y, y + FAR * dy], "o-", markevery=[0], color="C1",
                 label="new camera, chosen ray")
ax["world"].set(title="the true world and the cameras", xlim=(-2, 2), ylim=(-2, 2.5))
ax["world"].legend(loc="upper center", ncols=2)
ax["learned"].imshow(opacity * colour + 1 - opacity, origin="lower", extent=(-1, 1, -1, 1))
ax["learned"].set(title=f"what the network has learned in {STEPS} steps")
view_density, view_colour, _ = network(*points_on(new, 64))
view, weights, light, _ = blend(view_density, view_colour)
ax["strip"].imshow(np.clip([true_photo(new), view], 0, 1), aspect="auto", extent=(0, PIXELS, 2, 0))
ax["strip"].set(title="the new view", yticks=[0.5, 1.5], yticklabels=["true", "NeRF"], xlabel="pixel")
for key in ("world", "learned", "strip"):
    ax[key].grid(False)

t = NEAR + (np.arange(64) + 0.5) * (FAR - NEAR) / 64
inside = world(*points_on(new[PIXEL:PIXEL + 1], 64))[0][0] > 0
ax["ray"].fill_between(t, 0, 1.05, where=inside, color="0.85", step="mid", label="object")
ax["ray"].plot(t, light[PIXEL], label="light left T")
ax["ray"].bar(t, weights[PIXEL], 0.02, color="C1", label="weight of the sample")
ax["ray"].plot(t, view_density[PIXEL] / view_density[PIXEL].max(), color="C2", label="density (scaled)")
ax["ray"].set(title="inside the chosen ray", xlabel="distance along the ray", ylim=(0, 1.4))
ax["ray"].legend(loc="upper center", ncols=2)
steps, on_train, on_test = np.array(history).T
ax["psnr"].plot(steps, on_train, color="0.4", label="training photos")
ax["psnr"].plot(steps, on_test, color="C1", label="unseen views")
ax["psnr"].set(title="image quality", xlabel="training step", ylabel="PSNR (dB)")
ax["psnr"].legend()

print(f"network               {sum(p.size for p in params)} numbers")
print(f"training photos       {PHOTOS}: PSNR {on_train[-1]:.1f} dB")
print(f"8 unseen views        PSNR {on_test[-1]:.1f} dB")
plt.show()
