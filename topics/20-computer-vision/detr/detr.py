"""DETR and set prediction: one query per object.

Ten object queries (a box and class scores each) are trained by gradient descent.
The only thing that changes between the panels is who is responsible for an object.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from scipy.optimize import linear_sum_assignment  # the Hungarian step, as in the original DETR code

# --- knobs (same as on the page) ---------------------------------------
QUERIES = 10
BOX_LOSS = "both"     # both (L1 + GIoU), giou, iou
DISTURBANCE = 0.2     # random pushes by other training images, fading with time
STEPS = 300
SEED = 0

WIDE = 1.5            # the image is 1.5 wide and 1 high
OBJECTS = np.array([[0.3, 0.68, 0.34, 0.34], [0.62, 0.6, 0.26, 0.4],   # centre x, y, width, height
                    [1.2, 0.72, 0.3, 0.3], [1.05, 0.24, 0.42, 0.22]])
CLASSES = np.array([0, 1, 2, 1])                                       # disc, box, triangle
NO_OBJECT = 3
RULES = {"hungarian": "one query per object (DETR)", "nearest": "every query: its cheapest object",
         "three": "3 cheapest queries per object"}


def overlaps(a, b):
    """IoU and GIoU of every box in a with every box in b."""
    a, b = a[:, None], b[None]
    lo_a, hi_a = a[..., :2] - a[..., 2:] / 2, a[..., :2] + a[..., 2:] / 2
    lo_b, hi_b = b[..., :2] - b[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2
    shared = np.clip(np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b), 0, None).prod(-1)
    union = a[..., 2:].prod(-1) + b[..., 2:].prod(-1) - shared
    hull = (np.maximum(hi_a, hi_b) - np.minimum(lo_a, lo_b)).prod(-1)
    return shared / union, shared / union - (hull - union) / hull


def box_loss(boxes, targets):
    """Loss of every box (row) for every target (column)."""
    iou, giou = overlaps(boxes, targets)
    if BOX_LOSS == "iou":
        return 2 * (1 - iou)
    l1 = (abs(boxes[:, None] - targets[None]) / [WIDE, 1, WIDE, 1]).sum(-1)
    return (5 * l1 if BOX_LOSS == "both" else 0) + 2 * (1 - giou)


def to_boxes(z):      # four free numbers -> a box inside the image
    return 1 / (1 + np.exp(-z)) * [WIDE, 1, WIDE, 1]


def softmax(s):
    e = np.exp(s - s.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def assign(cost, rule):
    """Object index for every query, or -1 for "no object". cost has shape (queries, objects)."""
    owner = np.full(len(cost), -1)
    if rule == "hungarian":
        rows, cols = linear_sum_assignment(cost)
        owner[rows] = cols
    elif rule == "nearest":
        owner = cost.argmin(1)
    else:
        wanted = np.full_like(cost, np.inf)
        top = np.argsort(cost, 0)[:3]
        np.put_along_axis(wanted, top, np.take_along_axis(cost, top, 0), 0)
        owner = np.where(np.isfinite(wanted).any(1), wanted.argmin(1), -1)
    return owner


def count(z, s):
    """What a user sees: correct objects, duplicates and wrong boxes."""
    p = softmax(s)
    shown = [j for j in np.argsort(-p.max(1)) if p[j].argmax() != NO_OBJECT]
    found, duplicates, wrong = set(), 0, 0
    iou = overlaps(to_boxes(z), OBJECTS)[0]
    for j in shown:
        k = iou[j].argmax()
        if iou[j, k] < 0.5 or p[j].argmax() != CLASSES[k]:
            wrong += 1
        elif k in found:
            duplicates += 1
        else:
            found.add(k)
    return len(found), duplicates, wrong


def train(rule):
    rng = np.random.default_rng(SEED)
    x = rng.normal([0, 0, -1.4, -1.2, 0, 0, 0, 0],              # columns 0-3: box, 4-7: class scores
                   [1.1, 1.1, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3], (QUERIES, 8))
    m, v, owner, log = np.zeros_like(x), np.zeros_like(x), None, []
    for step in range(1, STEPS + 1):
        z, p = x[:, :4], softmax(x[:, 4:])
        previous, owner = owner, assign(box_loss(to_boxes(z), OBJECTS) - p[:, CLASSES], rule)
        busy = owner >= 0
        target = np.where(busy, CLASSES[owner], NO_OBJECT)
        g = np.zeros_like(x)
        g[:, 4:] = (p - np.eye(4)[target]) * np.where(busy, 1, 0.1)[:, None]   # "no object" counts a tenth
        mine = lambda z: box_loss(to_boxes(z), OBJECTS)[np.arange(QUERIES), owner]
        for d in range(4):                                      # numerical slope of the box loss
            e = np.eye(4)[d] * 1e-4
            g[:, d] = np.where(busy, (mine(z + e) - mine(z - e)) / 2e-4, 0)
        m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g**2        # Adam
        x -= 0.04 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.99**step)) + 1e-6)
        x[:, :4] += rng.normal(0, DISTURBANCE * np.exp(-step / 80), (QUERIES, 4))
        changes = 0 if previous is None else (owner != previous).sum()
        log.append((changes, *count(x[:, :4], x[:, 4:])))
    return x, np.array(log)


# --- train and draw -------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), height_ratios=[1.25, 1], layout="constrained")
print(f"{'rule':<36}{'found':>7}{'duplicates':>12}{'wrong':>7}{'target changes':>16}")
for (rule, label), (top, bottom) in zip(RULES.items(), axes.T):
    x, log = train(rule)
    for (cx, cy, w, h), c in zip(OBJECTS, CLASSES):
        corner = (cx - w / 2, cy - h / 2)
        shape = [Ellipse((cx, cy), w, h), plt.Rectangle(corner, w, h),
                 plt.Polygon([corner, (cx + w / 2, cy - h / 2), (cx, cy + h / 2)])][c]
        shape.set(facecolor=f"C{c}", alpha=0.3)
        top.add_patch(shape)
    for (cx, cy, w, h), p in zip(to_boxes(x[:, :4]), softmax(x[:, 4:])):
        c = p.argmax()
        style = dict(ec="0.6", lw=0.8, ls=":") if c == NO_OBJECT else dict(ec=f"C{c}", lw=1.8)
        top.add_patch(plt.Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False, **style))
    found, duplicates, wrong = log[-1, 1:]
    top.set(xlim=(0, WIDE), ylim=(0, 1), xticks=[], yticks=[], aspect="equal", title=label)
    top.set_xlabel(f"{found} of 4 found, {duplicates} duplicates, {wrong} wrong")
    bottom.plot(log[:, 0], color="C6", lw=0.9, label="queries changing target")
    bottom.plot(log[:, 2], color="C7", label="duplicates")
    bottom.set(xlabel="training step", ylim=(0, max(6, log[:, [0, 2]].max() + 0.5)))
    print(f"{label:<36}{found:>7}{duplicates:>12}{wrong:>7}{log[:, 0].sum():>16}")
axes[1, 0].legend()
plt.show()
