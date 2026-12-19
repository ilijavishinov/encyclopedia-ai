"""Object detection: anchors, box refinement, NMS and average precision.

A hand-made detector scores thousands of boxes by comparing the brightness
inside with a thin frame around it, then duplicates are removed and the result
is judged with precision-recall curves on 40 scenes.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SUPPRESS = "nms"        # none, nms, soft
NMS_LIMIT = 0.4         # overlap above which a box counts as a duplicate
REFINE = True           # move box edges while the score improves
SCORE_THRESHOLD = 0.5
MATCH_IOU = 0.5         # overlap needed to count as correct
SEED = 0

W, H = 96, 64
SIZES, RATIOS, STRIDE = [9, 13, 18, 25], [0.5, 1, 2], 3


def iou(a, b):
    """Overlap of every box in a with every box in b (boxes are x0, y0, x1, y1)."""
    a, b = a[:, None, :4], b[None, :, :4]
    side = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None)
    area = lambda q: (q[..., 2] - q[..., 0]) * (q[..., 3] - q[..., 1])
    shared = side[..., 0] * side[..., 1]
    return shared / (area(a) + area(b) - shared)


def make_scene(rng):
    """3 to 6 bright discs and boxes, overlapping at most a little, on a noisy background."""
    boxes, looks = np.zeros((0, 4)), []
    wanted = rng.integers(3, 7)
    for _ in range(60):
        if len(boxes) == wanted:
            break
        w = rng.integers(8, 28)
        h = int(np.clip(round(w * rng.uniform(0.6, 1.5)), 8, 30))
        x, y = rng.integers(2, W - w - 2), rng.integers(2, H - h - 2)
        new = np.array([[x, y, x + w, y + h]], float)
        if not len(boxes) or iou(boxes, new).max() < 0.35:
            boxes = np.r_[boxes, new]
            looks.append((rng.uniform(0.5, 0.95), rng.random() < 0.5))
    yy, xx = np.mgrid[:H, :W] + 0.5
    image = 0.22 + 0.06 * np.sin(xx / 11 + rng.uniform(0, 6)) * np.cos(yy / 9 + rng.uniform(0, 6))
    for (x0, y0, x1, y1), (brightness, square) in zip(boxes, looks):
        u, v = (2 * xx - x0 - x1) / (x1 - x0), (2 * yy - y0 - y1) / (y1 - y0)
        image[np.maximum(abs(u), abs(v)) < 1 if square else u**2 + v**2 < 1] = brightness
    return boxes, image + rng.normal(0, 0.09, (H, W))


def make_scorer(image):
    """Integral images make the sum over any box a matter of four look-ups."""
    sums = [np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0))) for a in (image, image**2)]

    def score(b):
        x0, y0, x1, y1 = b.T.astype(int)
        X0, Y0 = np.maximum(x0 - 2, 0), np.maximum(y0 - 2, 0)       # the frame, cut off at the image border
        X1, Y1 = np.minimum(x1 + 2, W), np.minimum(y1 + 2, H)
        box = lambda s, a, b, c, d: s[d, c] - s[b, c] - s[d, a] + s[b, a]
        n = (x1 - x0) * (y1 - y0)
        m = (X1 - X0) * (Y1 - Y0) - n
        inner = [box(s, x0, y0, x1, y1) / n for s in sums]
        frame = [(box(s, X0, Y0, X1, Y1) - i * n) / m for s, i in zip(sums, inner)]
        spread = inner[1] - inner[0] ** 2 + frame[1] - frame[0] ** 2
        contrast = (inner[0] - frame[0]) / np.sqrt(spread + 0.004)
        return 1 / (1 + np.exp(-4 * (contrast - 1.3)))

    return score


def anchors():
    grid = []
    for s in SIZES:
        for r in RATIOS:
            w, h = round(s * r**0.5), round(s / r**0.5)
            x, y = np.meshgrid(np.arange(0, W - w + 1, STRIDE), np.arange(0, H - h + 1, STRIDE))
            grid.append(np.c_[x.ravel(), y.ravel(), x.ravel() + w, y.ravel() + h])
    return np.concatenate(grid)


def detect(image):
    """All anchors with a score of at least 0.05, refined, best first. Columns: box, score."""
    score = make_scorer(image)
    boxes = anchors()
    p = score(boxes)
    boxes, p = boxes[p > 0.05], p[p > 0.05]
    for _ in range(6 if REFINE else 0):   # try moving each edge by 1 or 2 pixels, keep the best move
        trials = [boxes]
        for edge in range(4):
            for step in (-2, -1, 1, 2):
                t = boxes.copy()
                t[:, edge] += step
                ok = (t[:, :2] >= 0).all(1) & (t[:, 2:] <= [W, H]).all(1) & (t[:, 2:] - t[:, :2] >= 5).all(1)
                trials.append(np.where(ok[:, None], t, boxes))
        trials = np.array(trials)
        values = np.array([score(t) for t in trials])
        best = values.argmax(0)
        boxes, p = trials[best, np.arange(len(boxes))], values.max(0)
    return np.c_[boxes, p][np.argsort(-p)][:400]


def suppress(dets):
    """Keep the best box, delete (or for soft-NMS: fade) what overlaps it, repeat."""
    if SUPPRESS == "none":
        return dets
    left, keep = dets.copy(), []
    while len(left):
        k = left[:, 4].argmax()
        keep.append(left[k])
        left = np.delete(left, k, 0)
        overlap = iou(left, keep[-1][None])[:, 0]
        if SUPPRESS == "nms":
            left = left[overlap <= NMS_LIMIT]
        else:
            left[:, 4] *= np.exp(-(overlap**2) / NMS_LIMIT**2)
            left = left[left[:, 4] >= 0.05]
    return np.array(keep).reshape(-1, 5)


def match(dets, truth, limit):
    """Best score first: a detection is correct if it overlaps an unclaimed object enough."""
    correct, free = np.zeros(len(dets), bool), np.ones(len(truth), bool)
    overlap = iou(dets, truth)
    for i in range(len(dets)):
        k = np.argmax(np.where(free, overlap[i], -1))
        if free[k] and overlap[i, k] >= limit:
            correct[i], free[k] = True, False
    return correct, free


def precision_recall(scenes, limit):
    hits = np.concatenate([match(d, t, limit)[0] for t, d in scenes])
    scores = np.concatenate([d[:, 4] for _, d in scenes])
    hits = hits[np.argsort(-scores, kind="stable")].cumsum()
    recall, precision = hits / sum(len(t) for t, _ in scenes), hits / np.arange(1, len(hits) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]      # make it non-increasing
    return recall, precision, np.sum(np.diff(recall, prepend=0) * envelope), np.sort(-scores)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
raw = [(truth, image, detect(image)) for truth, image in (make_scene(rng) for _ in range(40))]
scenes = [(truth, suppress(dets)) for truth, _, dets in raw]
limits = np.arange(0.5, 0.951, 0.05)
aps = [precision_recall(scenes, t)[2] for t in limits]
recall, precision, ap, order = precision_recall(scenes, MATCH_IOU)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["before", "after"], ["pr", "ap"]], figsize=(9, 6.2), layout="constrained")
truth, image, dets = raw[0]
for key, boxes, title in [("before", dets, "before clean-up"), ("after", scenes[0][1], SUPPRESS)]:
    boxes = boxes[boxes[:, 4] >= SCORE_THRESHOLD]
    correct, missed = match(boxes, truth, MATCH_IOU)
    ax[key].imshow(image, cmap="gray", vmin=0, vmax=1, extent=(0, W, H, 0))
    for b, color, lw in ([(b, "C1", 2) for b in truth[missed]] + [(b, "C7", 0.8) for b in boxes[~correct]]
                         + [(b, "C2", 2) for b in boxes[correct]]):
        ax[key].add_patch(plt.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec=color, lw=lw))
    ax[key].set(xticks=[], yticks=[], xlabel=f"{missed.sum()} of {len(truth)} objects missed (orange)",
                title=f"{title}: {correct.sum()} correct (green), {(~correct).sum()} false (red)")
    ax[key].grid(False)
ax["pr"].plot(recall, precision)
at = np.searchsorted(order, -SCORE_THRESHOLD, side="right") - 1
ax["pr"].plot(recall[at], precision[at], "o", color="C1", ms=8, label=f"score ≥ {SCORE_THRESHOLD}")
ax["pr"].set(title=f"AP = {ap:.2f} at IoU ≥ {MATCH_IOU}", xlabel="recall", ylabel="precision",
             xlim=(0, 1), ylim=(0, 1.05))
ax["pr"].legend(loc="lower left")
ax["ap"].bar(limits, aps, 0.04)
ax["ap"].axhline(np.mean(aps), color="0.5", ls="--")
ax["ap"].set(title=f"mean over ten overlap limits: mAP = {np.mean(aps):.2f}", xlabel="IoU needed",
             ylabel="average precision", ylim=(0, 1.05))

print(f"anchors per image     {len(anchors()):,}")
print(f"AP at IoU {MATCH_IOU:<12}{ap:.3f}")
print(f"mAP (0.50 to 0.95)    {np.mean(aps):.3f}")
print(f"at score {SCORE_THRESHOLD}          precision {precision[at]:.2f}, recall {recall[at]:.2f}")
plt.show()
