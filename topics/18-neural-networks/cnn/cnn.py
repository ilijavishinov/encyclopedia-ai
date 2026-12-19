"""One convolutional block: convolution, ReLU, max-pooling.

Draws a small picture, slides a 3x3 kernel over it and shows what each stage of a typical CNN block
does to it.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
KERNEL = "sobel x"   # any key of KERNELS
IMAGE = "seven"      # seven, ring, square, plus
STRIDE = 1           # 1 to 3
PADDING = 1          # zeros around the picture, 0 to 2
BIAS = 0.0           # -2 to 2

N = 28               # the picture has N x N pixels
KERNELS = {
    "sobel x": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],           # vertical edges
    "sobel y": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],           # horizontal edges
    "laplacian": [[0, 1, 0], [1, -4, 1], [0, 1, 0]],           # all edges
    "blur": [[1 / 16, 2 / 16, 1 / 16], [2 / 16, 4 / 16, 2 / 16], [1 / 16, 2 / 16, 1 / 16]],
    "sharpen": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
    "emboss": [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]],
    "diagonal": [[2, -1, -1], [-1, 2, -1], [-1, -1, 2]],       # lines from top left to bottom right
    "identity": [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
}
STROKES = {          # line segments (x, y) -> (x, y)
    "seven": [((7, 6), (21, 6)), ((21, 6), (12, 23)), ((11, 14), (19, 14))],
    "plus": [((14, 5), (14, 23)), ((5, 14), (23, 14))],
}


def draw_picture():
    """Grey values from 0 to 1: pixels near a 3-pixel-wide pen stroke are white."""
    y, x = np.mgrid[:N, :N] + 0.5                              # pixel centres
    if IMAGE == "ring":
        distance = abs(np.hypot(x - 14, y - 14) - 8)
    elif IMAGE == "square":
        distance = abs(np.maximum(abs(x - 14), abs(y - 14)) - 7)
    else:
        distance = np.full((N, N), np.inf)
        for (x0, y0), (x1, y1) in STROKES[IMAGE]:
            dx, dy = x1 - x0, y1 - y0                          # nearest point of the segment
            along = np.clip(((x - x0) * dx + (y - y0) * dy) / (dx**2 + dy**2), 0, 1)
            distance = np.minimum(distance, np.hypot(x - x0 - along * dx, y - y0 - along * dy))
    return np.clip(1.5 + 0.5 - distance, 0, 1)


def convolve(image, kernel):
    """The same nine weights at every position: multiply a 3x3 patch by the kernel and add up."""
    padded = np.pad(image, PADDING)
    size = (N - 3 + 2 * PADDING) // STRIDE + 1
    out = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            patch = padded[i * STRIDE:i * STRIDE + 3, j * STRIDE:j * STRIDE + 3]
            out[i, j] = np.sum(patch * kernel) + BIAS
    return out


def max_pool(a):
    """Keep the strongest response of every 2x2 block."""
    n = len(a) // 2
    return a[:2 * n, :2 * n].reshape(n, 2, n, 2).max(axis=(1, 3))


# --- compute ------------------------------------------------------------
kernel = np.array(KERNELS[KERNEL], float)
image = draw_picture()
feature_map = convolve(image, kernel)
activated = np.maximum(feature_map, 0)                         # ReLU: keep only positive evidence
pooled = max_pool(activated)

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(10.5, 7), layout="constrained")
limit, top = abs(feature_map).max() or 1, activated.max() or 1
row, col = np.unravel_index(activated.argmax(), activated.shape)   # the position that fits best
y0, x0 = row * STRIDE - PADDING, col * STRIDE - PADDING
patch = np.pad(image, 2)[y0 + 2:y0 + 5, x0 + 2:x0 + 5]
panels = [(image, "gray", 0, 1, f"input, {N}x{N}"),
          (kernel, "RdBu_r", -abs(kernel).max(), abs(kernel).max(), f"kernel: {KERNEL}"),
          (feature_map, "RdBu_r", -limit, limit, f"convolution, {len(feature_map)}x{len(feature_map)}"),
          (activated, "Blues", 0, top, "after ReLU"),
          (pooled, "Blues", 0, top, f"after 2x2 max-pooling, {len(pooled)}x{len(pooled)}"),
          (patch, "gray", 0, 1, f"best-matching patch, output {feature_map[row, col]:.2f}")]
for ax, (data, cmap, low, high, title) in zip(axes.flat, panels):
    ax.imshow(data, cmap=cmap, vmin=low, vmax=high)
    ax.set(title=title, xticks=[], yticks=[])
    ax.grid(False)
for ax, data in [(axes[0, 1], kernel), (axes[1, 2], patch)]:
    for (i, j), value in np.ndenumerate(data):
        ax.text(j, i, f"{value:.3g}", ha="center", va="center", fontsize=13,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 2})
axes[0, 0].add_patch(plt.Rectangle((x0 - 0.5, y0 - 0.5), 3, 3, fill=False, color="C3", lw=2.5))
for ax in (axes[0, 2], axes[1, 0]):
    ax.add_patch(plt.Rectangle((col - 0.5, row - 0.5), 1, 1, fill=False, color="C3", lw=2))

print(f"input          {N} x {N}")
print(f"output size    floor(({N} - 3 + {2 * PADDING}) / {STRIDE}) + 1 = {len(feature_map)}")
print(f"after pooling  {len(pooled)} x {len(pooled)}")
print(f"weights        9 + 1 bias (a fully connected neuron would need {N * N} + 1)")
print(f"feature map    from {feature_map.min():.2f} to {feature_map.max():.2f}")
plt.show()
