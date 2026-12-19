"""ConvNeXt: turning a ResNet-50 into a modern convolutional network, one change at a time.

Counts the multiplications of every step of the published roadmap and computes how far one output unit
effectively sees. The accuracies are copied from the paper (Liu et al., 2022), not computed here.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
STEP = 8               # 0 = ResNet-50 ... 13 = ConvNeXt-T; compared with ResNet-50 in the lower row
KERNEL = 7             # size of the depthwise filters from step 8 on: 3, 5, 7, 9, 11, 31
STRENGTH = 1.0         # strength of the filters relative to the shortcut, 0.1 to 4

ROADMAP = [("ResNet-50, 2015 recipe", 76.13), ("better training", 78.82), ("stages 3:3:9:3", 79.36),
           ("4x4 patches at the start", 79.51), ("depthwise filters", 78.28),
           ("wider: 64 to 96 channels", 80.50),
           ("inverted bottleneck", 80.64), ("depthwise filter first", 79.92), ("7x7 filters", 80.57),
           ("GELU for ReLU", 80.62), ("only one activation", 81.27), ("only one normalisation", 81.41),
           ("layer normalisation", 81.47), ("separate downsampling", 81.97)]
PAPER_COUNT = [4.09, 4.09, 4.53, 4.42, 2.35, 5.27, 4.64, 4.07, 4.15, 4.15, 4.15, 4.15, 4.46, 4.49]
SWIN_T = 81.30


def network(step, kernel):
    """List of layers (role, filter size, stride, channels in, channels out, groups, output resolution)."""
    depthwise, inverted, first, separate = step >= 4, step >= 6, step >= 7, step >= 13
    width, size = 96 if step >= 5 else 64, kernel if step >= 8 else 3
    blocks = [3, 3, 9, 3] if step >= 2 else [3, 4, 6, 3]
    if step >= 3:
        layers = [("stem", 4, 4, 3, width, 1, 56)]
    else:
        layers = [("stem", 7, 2, 3, 64, 1, 112), ("pool", 3, 2, 0, 0, 1, 56)]
    c, res = width, 56
    for stage in range(4):
        d = width * 2**stage
        out, middle = (d, 4 * d) if inverted else (4 * d, d)
        for block in range(blocks[stage]):
            stride = 2 if stage and not block else 1
            if separate and stride == 2:
                res, stride = res // 2, 1
                layers.append(("down", 2, 2, c, out, 1, res))
                c = out
            new = res // stride
            if first:                                    # filter, widen, narrow
                layers += [("space", size, stride, c, c, c, new), ("mix", 1, 1, c, middle, 1, new)]
            else:                                        # 1x1, filter, 1x1
                groups = middle if depthwise else 1
                layers += [("mix", 1, 1, c, middle, 1, res),
                           ("space", size, stride, middle, middle, groups, new)]
            layers.append(("mix", 1, 1, middle, out, 1, new))
            if c != out or stride == 2:
                layers.append(("shortcut", 1, stride, c, out, 1, new))
            c, res = out, new
    return layers + [("classifier", 1, 1, c, 1000, 1, 1)]


def multiplications(layers, role=None):
    chosen = [layer for layer in layers if role in (None, layer[0])]
    return sum(k * k * ci * co // g * r * r for _, k, s, ci, co, g, r in chosen) / 1e9


def parameters(layers):
    return sum(k * k * ci * co // g for _, k, s, ci, co, g, _ in layers) / 1e6


def spread(G, k, s):
    """Each unit shares its influence equally among the k x k inputs it reads (step s between units)."""
    n, pad = len(G), 0 if k == s else (k - 1) // 2
    A = np.zeros((n, n * s))
    for i in range(n):
        a = i * s - pad
        A[i, max(a, 0):a + k] = 1 / k
    return A.T @ G @ A


def influence(layers, size=896):
    """Expected squared gradient of one output unit at every pixel, for random weights (Luo et al., 2016)."""
    G = np.zeros((size // 32, size // 32))
    G[size // 64, size // 64] = 1
    for name, k, s, *_ in reversed(layers):
        if name == "space":                              # a block: filters plus shortcut
            through = spread(G, k, s) * STRENGTH / (1 + STRENGTH)
            through[::s, ::s] += G / (1 + STRENGTH)
            G = through
        elif name in ("stem", "pool", "down"):
            G = spread(G, k, s)
    return G / G.sum()


def square(G, share):
    """Side of the square around the centre that holds this share of the influence."""
    x = np.arange(len(G)) + 0.5
    cx, cy = G.sum(0) @ x, G.sum(1) @ x
    side = 2 * np.maximum(abs(x[:, None] - cy), abs(x[None] - cx))
    order = np.argsort(side, axis=None)
    return side.ravel()[order][np.searchsorted(G.ravel()[order].cumsum(), share)], cx, cy


def theoretical_field(layers):
    field, jump = 1, 1
    for name, k, s, *_ in layers:
        if name not in ("shortcut", "classifier"):
            field, jump = field + (k - 1) * jump, jump * s
    return field


# --- draw ---------------------------------------------------------------
names, top1 = zip(*ROADMAP)
counts = [multiplications(network(i, 7)) for i in range(14)]
rows = np.arange(14)
fig = plt.figure(figsize=(9, 8.4), layout="constrained")
upper, lower = fig.subfigures(2, 1, height_ratios=[1, 0.95])
left, right = upper.subplots(1, 2, sharey=True, width_ratios=[1.6, 1])
for ax, values, color, title in [(left, top1, "C0", "top-1 accuracy in % (paper; axis starts at 75)"),
                                 (right, counts, "C2", "billion multiplications")]:
    bars = ax.barh(rows, values, color=[color if i != STEP else "C1" for i in rows])
    ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_title(title)
left.set(yticks=rows, xlim=(75, 83))
left.set_yticklabels([f"{i} {name}" for i, name in enumerate(names)], fontsize=9)
left.invert_yaxis()
left.axvline(SWIN_T, color="C4", ls="--", label="Swin-T")
left.legend(loc="upper right")
right.set_xlim(0, 6.2)

chosen = {"ResNet-50": network(1, 3), f"step {STEP}: {names[STEP]}": network(STEP, KERNEL)}
for ax, (title, layers) in zip(lower.subplots(1, 2), chosen.items()):
    G = influence(layers)
    n = len(G)
    cells = G.reshape(n // 4, 4, n // 4, 4).sum((1, 3))
    ax.imshow(cells**0.4, extent=(0, n, n, 0), cmap="Blues")
    most, cx, cy = square(G, 0.9)
    squares = [(224, "black", "image (224 px)"), (most, "C1", f"90% of the influence ({most:.0f} px)")]
    for side, color, label in squares:
        corner = (cx - side / 2, cy - side / 2)
        ax.add_patch(plt.Rectangle(corner, side, side, fill=False, ec=color, lw=1.8, label=label))
    ax.set(title=title, xlim=(224, 672), ylim=(672, 224), xticks=[], yticks=[])
    ax.grid(False)
    ax.legend(loc="lower center", fontsize=8)
    print(f"{title:28s} {multiplications(layers):.2f} billion multiplications "
          f"({multiplications(layers, 'space') / multiplications(layers):.1%} in the spatial filters), "
          f"{parameters(layers):.1f} M weights")
    print(f"{'':28s} sees {theoretical_field(layers)} px in theory, "
          f"90% of the influence within {most:.0f} px")
print("counted here minus paper:    ", *[f"{a - b:+.2f}" for a, b in zip(counts, PAPER_COUNT)])
plt.show()
