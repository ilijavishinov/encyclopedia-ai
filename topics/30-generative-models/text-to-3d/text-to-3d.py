"""3-D generation by score distillation (DreamFusion), in flatland.

A disc-shaped scene of density and colour is optimised until an image model likes every
one-row picture of it. Without viewpoint information the head grows faces all around.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TOLD = ["object", "words", "exact"]   # what the image model knows about the camera
FRONT_BIAS = 2.5                      # its preference for front views (0 = none)
NOISE_START = 3.0                     # noise level at the start, falls to 0.12
STEPS = 600
SEED = 1

GRID, PIXELS, SAMPLES, VIEWS = 24, 21, 24, 24
CAMERAS, LR, DENSITY = 4, 0.1, 15
BACKGROUND = np.full(3, 0.95)
SKIN, HAIR, EYE, NOSE = [.95, .65, .35], [.25, .35, .6], [.05, .05, .1], [.85, .2, .2]
delta = 2 / SAMPLES
axis = (np.arange(GRID) + 0.5) / GRID * 2 - 1
yy, xx = np.meshgrid(axis, axis, indexing="ij")


def wrap(angle):
    return np.angle(np.exp(1j * angle))


def rays(phi):
    """For every ray sample of a camera at angle phi (0 = front): 4 grid points and their weights."""
    u, t = np.linspace(-0.9, 0.9, PIXELS)[:, None], np.linspace(-1, 1, SAMPLES)
    x, y = u * np.cos(phi) - t * np.sin(phi), u * np.sin(phi) + t * np.cos(phi)
    fx, fy = (np.clip((v + 1) / 2 * GRID - 0.5, 0, GRID - 1.001) for v in (x, y))
    ix, iy = fx.astype(int), fy.astype(int)
    a, b, corner = fx - ix, fy - iy, iy * GRID + ix
    return (np.stack([corner, corner + 1, corner + GRID, corner + GRID + 1], -1),
            np.stack([(1 - b) * (1 - a), (1 - b) * a, b * (1 - a), b * a], -1))


def render(density, colour, ray):
    """Volume rendering: the colour of a pixel mixes the points on its ray that are dense and not hidden."""
    index, w = ray
    s, c = (density[index] * w).sum(-1), (colour[index] * w[..., None]).sum(-2)
    through = np.exp(-delta * s.cumsum(1))                                # light left after each sample
    weight = np.hstack([np.ones((PIXELS, 1)), through[:, :-1]]) - through
    return (weight[..., None] * c).sum(1) + through[:, -1:] * BACKGROUND, (c, through, weight)


def backward(g, cache, ray):
    """Gradient of the scene from the gradient g of the picture."""
    (c, through, weight), (index, w) = cache, ray
    q = (c * g[:, None]).sum(-1)
    behind = (weight * q)[:, ::-1].cumsum(1)[:, ::-1] - weight * q + through[:, -1:] * (g @ BACKGROUND)[:, None]
    to_density = delta * (through * q - behind)[..., None] * w
    to_colour = weight[..., None] * w
    return (np.bincount(index.ravel(), to_density.ravel(), GRID ** 2),
            np.stack([np.bincount(index.ravel(), (to_colour * g[:, None, None, k]).ravel(), GRID ** 2)
                      for k in range(3)], -1))


# --- the true head and its pictures: all that the image model knows ---------
angle = np.abs(np.degrees(np.arctan2(xx, -yy))).ravel()
true_density = (25 / (1 + np.exp((np.hypot(xx, yy) - 0.62) / 0.04))).ravel()
true_colour = np.select([c[:, None] for c in (angle < 8, np.abs(angle - 32) < 11, angle < 80)],
                        [NOSE, EYE, SKIN], HAIR)
angles = np.arange(VIEWS) / VIEWS * 2 * np.pi
pictures = np.array([render(true_density, true_colour, rays(a))[0] for a in angles])


def expectation(phi, told):
    """Log-probability of each known picture before looking, for a camera at phi."""
    if told == "exact":
        return -(np.degrees(wrap(angles - phi)) / 12) ** 2 / 2
    sector = lambda a: np.digitize(np.degrees(wrap(a)), [-136, -44, 44, 136]) % 4     # back, left, front, right
    other = sector(angles) != sector(phi)
    return FRONT_BIAS * np.cos(angles) - (12 * other if told == "words" else 0)


def denoise(z, s, phi, told):
    score = expectation(phi, told) - ((z - pictures) ** 2).sum((1, 2)) / (2 * (s * s + 0.03 ** 2))
    p = np.exp(score - score.max())
    return np.tensordot(p / p.sum(), pictures, axes=1)


def sculpt(told):
    rng = np.random.default_rng(SEED)
    raw = np.column_stack([(1.5 - 3.5 * np.hypot(xx, yy)).ravel(), np.zeros((GRID ** 2, 3))])
    raw += 0.1 * rng.normal(size=raw.shape)                              # grey fog
    m, v = np.zeros_like(raw), np.zeros_like(raw)
    for step in range(1, STEPS + 1):
        density, colour = DENSITY * np.logaddexp(0, raw[:, 0]), 1 / (1 + np.exp(-raw[:, 1:]))
        level, grad = NOISE_START * (0.12 / NOISE_START) ** (step / STEPS), np.zeros_like(raw)
        for k in range(CAMERAS):
            phi = (k + rng.random()) / CAMERAS * 2 * np.pi
            ray, s = rays(phi), level * np.exp(-0.7 * rng.random())
            x, cache = render(density, colour, ray)
            wish = x - denoise(x + s * rng.normal(size=x.shape), s, phi, told)     # score distillation
            gd, gc = backward(wish / CAMERAS, cache, ray)
            grad += np.column_stack([(gd * DENSITY + 0.002) / (1 + np.exp(-raw[:, 0])), gc * colour * (1 - colour)])
        m, v = 0.9 * m + 0.1 * grad, 0.99 * v + 0.01 * grad ** 2                   # Adam
        raw -= LR * m / (1 - 0.9 ** step) / (np.sqrt(v / (1 - 0.99 ** step)) + 1e-8)
    return DENSITY * np.logaddexp(0, raw[:, 0]), 1 / (1 + np.exp(-raw[:, 1:]))


around = (np.arange(48) - 24) / 48 * 2 * np.pi                           # from -180 to 172.5 degrees


def survey(density, colour):
    """Pictures from all around, the visible part of the scene, share of directions that show a face."""
    views, seen = [], np.zeros(GRID ** 2)
    for phi in around:
        ray = rays(phi)
        x, (_, _, weight) = render(density, colour, ray)
        views.append(x)
        seen += np.bincount(ray[0].ravel(), (weight[..., None] * ray[1]).ravel(), GRID ** 2)
    views = np.array(views)
    nearest = ((views[:, None] - pictures) ** 2).mean((2, 3)).argmin(1)
    return views, np.clip(seen / 6, 0, 1), np.mean(np.abs(wrap(angles[nearest])) < np.radians(50))


# --- compute and draw -----------------------------------------------------
scenes = [("true head", (true_density, true_colour))] + [(f'told: "{t}"', sculpt(t)) for t in TOLD]
reference = survey(true_density, true_colour)[0]
fig, axes = plt.subplots(2, len(scenes), figsize=(9, 5.8), layout="constrained", squeeze=False)
print(f"front bias {FRONT_BIAS}, noise from {NOISE_START} to 0.12, {STEPS} steps")
for (name, scene), (top, low) in zip(scenes, axes.T):
    views, seen, faces = survey(*scene)
    error = np.sqrt(((views - reference) ** 2).mean())
    print(f"{name:<16} directions that show a face {faces:4.0%}   error of the views {error:.3f}")
    top.imshow((seen[:, None] * scene[1] + 1 - seen[:, None]).reshape(GRID, GRID, 3), origin="lower")
    top.set(title=name, xlabel="front", xticks=[], yticks=[])
    low.imshow(views.clip(0, 1), aspect="auto", extent=(0, PIXELS, 180, -180))
    low.set(title=f"face seen from {faces:.0%}", xlabel="pixel", xticks=[], yticks=[])
    top.grid(False)
    low.grid(False)
axes[0, 0].set_ylabel("object from above")
axes[1, 0].set_ylabel("what cameras around it see")
axes[1, 0].set_yticks([-180, -90, 0, 90, 180], ["back", "left", "front", "right", "back"])
plt.show()
