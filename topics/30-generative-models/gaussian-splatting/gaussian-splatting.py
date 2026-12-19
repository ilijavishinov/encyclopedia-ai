"""Gaussian splatting in 2-D: paint an image with soft coloured ellipses.

Every Gaussian has a centre, a shape and a colour. The image they add up to is
compared with the target, and gradient descent moves, stretches and recolours them.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
N_GAUSSIANS = 60       # 6 to 160
TARGET = "house"       # house (sun, hill and house), rings
LEARNING_RATE = 0.02   # 0.002 to 0.05
STEPS = 600
SHOW_ELLIPSES = True   # draw the 1-sigma outline of every Gaussian
SEED = 4
SIZE = 40              # the image has SIZE x SIZE pixels

grid = (np.arange(SIZE) + 0.5) / SIZE
px, py = [a.ravel() for a in np.meshgrid(grid, grid)]     # pixel centres, y points up


def target_image():
    """RGB colour of every pixel, shape (pixels, 3). Later shapes are painted over earlier ones."""
    if TARGET == "rings":
        d = np.hypot(px - 0.5, py - 0.5)
        shapes = [(d < 9, (0.95, 0.95, 0.9)), (d < 0.34, (0.9, 0.35, 0.3)),
                  (d < 0.22, (0.2, 0.35, 0.8)), (d < 0.1, (0.95, 0.8, 0.2))]
    else:
        shapes = [(px > -1, (0.65, 0.8, 0.95)),                                              # sky
                  (py < 0.25 + 0.12 * np.sin(5 * px), (0.3, 0.6, 0.3)),                      # hill
                  ((py > 0.5) & (abs(px - 0.34) < 1.1 * (0.66 - py)), (0.4, 0.2, 0.15)),     # roof
                  ((abs(px - 0.34) < 0.14) & (abs(py - 0.375) < 0.125), (0.75, 0.25, 0.2)),  # wall
                  (np.hypot(px - 0.78, py - 0.8) < 0.11, (0.98, 0.8, 0.2))]                  # sun
    image = np.zeros((SIZE * SIZE, 3))
    for inside, rgb in shapes:
        image[inside] = rgb
    return image


def splat(shape):
    """How strongly each Gaussian covers each pixel: exp(-|L^T (p - mu)|^2 / 2), shape (N, pixels)."""
    # the inverse covariance is L L^T with L = [[e^u1, 0], [l21, e^u3]]: a valid ellipse for any numbers
    mx, my, u1, l21, u3 = shape.T[:, :, None]
    dx, dy = px - mx, py - my
    a, b = np.exp(u1) * dx + l21 * dy, np.exp(u3) * dy    # the two components of L^T (p - mu)
    q = a**2 + b**2
    return np.where(q > 25, 0, np.exp(-q / 2)), dx, dy, a, b


def gradients(shape, color, target):
    """Mean squared error and its gradient for all parameters, by the chain rule."""
    w, dx, dy, a, b = splat(shape)
    error = w.T @ color - target                          # render minus target
    d_image = 2 * error / error.size
    d_color = w @ d_image
    d_q = -0.5 * w * (color @ d_image.T)                  # d loss / d q for each Gaussian and pixel
    l1, l3, l21 = np.exp(shape[:, 2:3]), np.exp(shape[:, 4:5]), shape[:, 3:4]
    d_shape = np.stack([(d_q * -2 * a * l1).sum(1),                  # centre x
                        (d_q * -2 * (a * l21 + b * l3)).sum(1),      # centre y
                        (d_q * 2 * a * dx * l1).sum(1),              # u1
                        (d_q * 2 * a * dy).sum(1),                   # l21
                        (d_q * 2 * b * dy * l3).sum(1)], axis=1)     # u3
    return (error**2).mean(), d_shape, d_color


# --- fit with Adam ------------------------------------------------------
rng = np.random.default_rng(SEED)
target = target_image()
shape = np.c_[rng.random((N_GAUSSIANS, 2)), np.full(N_GAUSSIANS, np.log(10)), np.zeros(N_GAUSSIANS),
              np.full(N_GAUSSIANS, np.log(10))]           # round blobs with standard deviation 0.1
color = 0.2 * np.sqrt(60 / N_GAUSSIANS) + rng.normal(0, 0.03, (N_GAUSSIANS, 3))
params = [shape, color]
speed = [np.array([1, 1, 6, 30, 6]), 2]                   # step sizes that suit each kind of parameter
m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
snapshots, errors = {0: splat(shape)[0].T @ color}, []
for step in range(1, STEPS + 1):
    mse, *grads = gradients(shape, color, target)
    errors.append(mse)
    for p, g, mi, vi, s in zip(params, grads, m, v, speed):
        mi += 0.1 * (g - mi)
        vi += 0.001 * (g**2 - vi)
        p -= LEARNING_RATE * s * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-10)
    shape[:, :2] = shape[:, :2].clip(-0.1, 1.1)           # keep the centres near the image
    shape[:, [2, 4]] = shape[:, [2, 4]].clip(0.5, 6)      # and the sizes reasonable
    if step in (30, STEPS):
        snapshots[step] = splat(shape)[0].T @ color

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 8), layout="constrained")
axes = fig.subplot_mosaic([["target", "0", "30"], ["final", "final", "error"]], height_ratios=[1, 1.6],
                          width_ratios=[1, 1, 1.25])


def show(ax, image, title):
    ax.imshow(image.reshape(SIZE, SIZE, 3).clip(0, 1), origin="lower", extent=(0, 1, 0, 1))
    ax.set(title=title, xticks=[], yticks=[])
    ax.grid(False)


show(axes["target"], target, "target")
show(axes["0"], snapshots[0], "render at the start")
show(axes["30"], snapshots.get(30, snapshots[STEPS]), f"render after {min(30, STEPS)} steps")
show(axes["final"], snapshots[STEPS], f"render after {STEPS} steps ({N_GAUSSIANS} Gaussians)")
if SHOW_ELLIPSES:
    circle = np.stack([np.cos(t := np.linspace(0, 2 * np.pi, 60)), np.sin(t)])
    for mx, my, u1, l21, u3 in shape:
        L = np.array([[np.exp(u1), 0], [l21, np.exp(u3)]])
        axes["final"].plot(*(np.array([[mx], [my]]) + np.linalg.solve(L.T, circle)), "k", lw=0.6)
    axes["final"].set(xlim=(0, 1), ylim=(0, 1))
axes["error"].plot(range(STEPS), errors)
axes["error"].set(title="mean squared pixel error", xlabel="step", yscale="log")

print(f"parameters       {N_GAUSSIANS * 8} ({N_GAUSSIANS} Gaussians x 8)")
print(f"numbers to fit   {SIZE * SIZE * 3} (pixels x channels)")
for step in sorted({1, 50, 100, 300, STEPS}):
    if step <= STEPS:
        print(f"MSE at step {step:<4} {errors[step - 1]:.4f}")
plt.show()
