"""Computer-use agents: hitting small buttons from a screenshot.

A model points at targets in a shrunken screenshot and its hand shakes. Which targets does it hit,
how often is the whole task right, and how much do zooming in and looking again after each click help?
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
POINTING = "xy"          # "xy": coordinates, "list": accessibility tree, "both": list if possible
SCREENSHOT_WIDTH = 1000  # pixels; the real screen has 1600
ERROR = 5.0              # typical pointing error in screenshot pixels
BANNER = 0.03            # chance that a banner pops up before a click
LOOK_AGAIN = False       # check the screen after every click
ZOOM = False             # zoom in 3 times before targets under 40 pixels
RUNS = 4000              # simulated runs, to check the formula
SEED = 0

SCREEN = (1600, 860)
NOTICE, LIST_OK = 0.9, 0.98    # chance to notice a miss; chance to pick the right element from a list
TARGETS = [                    # name, x, y, width, height on the real screen, is it in the list?
    ("field To", 90, 264, 560, 54, True), ("day 17", 570, 496, 72, 40, True),
    ("button +", 860, 190, 34, 34, True), ("checkbox", 760, 306, 22, 22, True),
    ("seat 14", 1010, 472, 34, 34, False), ("button Book", 760, 680, 300, 70, True)]


def real_error(size, width, zoom):
    """Typical error on the real screen."""
    return ERROR * SCREEN[0] / width / (3 if zoom and size < 40 else 1)


def inside(size, error):
    """Chance that a normal error stays within half the size of the target."""
    return 2 * norm.cdf(size / 2 / error) - 1


def hit_chance(target, width, zoom):
    _, _, _, w, h, in_list = target
    if POINTING != "xy" and in_list:
        p = LIST_OK
    elif POINTING == "list":
        p = 0.0                                        # not in the list: the agent cannot choose it
    else:
        error = real_error(min(w, h), width, zoom)
        p = inside(w, error) * inside(h, error)
    return p * (1 - BANNER)


def task_success(width, look_again, zoom):
    """All steps must be right. With looking again only an unnoticed miss is fatal."""
    p = np.array([hit_chance(t, width, zoom) for t in TARGETS])
    return np.prod(p / (1 - (1 - p) * NOTICE) if look_again else p)


def simulate(rng):
    """The same, click by click."""
    p = np.array([hit_chance(t, SCREENSHOT_WIDTH, ZOOM) for t in TARGETS])
    good = np.ones(RUNS, bool)
    for chance in p:
        waiting = np.ones(RUNS, bool)                  # runs that still have to make this click
        for _ in range(100):
            hit = rng.random(RUNS) < chance
            noticed = LOOK_AGAIN & (rng.random(RUNS) < NOTICE)
            good &= ~(waiting & ~hit & ~noticed)
            waiting &= ~hit & noticed
    return (good & ~waiting).mean()


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
widths = np.arange(500, 1601, 20)
settings = [("one look, then all clicks", False, False, "C1"), ("+ zoom", False, True, "C3"),
            ("look again after each click", True, False, "C0"), ("look again + zoom", True, True, "C6")]
now = task_success(SCREENSHOT_WIDTH, LOOK_AGAIN, ZOOM)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["screen", "screen"], ["task", "size"]], figsize=(9, 8.2),
                             height_ratios=[1.45, 1], layout="constrained")
s = ax["screen"]
for target in TARGETS:
    name, x, y, w, h, in_list = target
    p = hit_chance(target, SCREENSHOT_WIDTH, ZOOM)
    color = "C5" if p > 0.95 else "C3" if p > 0.8 else "C7"
    s.add_patch(plt.Rectangle((x, y), w, h, fc="0.93", ec=color, lw=2))
    s.annotate(f"{name}: {p:.0%}", (x + w / 2, y - 12), ha="center", color=color, weight="bold")
    if POINTING == "xy" or (POINTING == "both" and not in_list):
        error = real_error(min(w, h), SCREENSHOT_WIDTH, ZOOM)
        cx, cy = rng.normal([[x + w / 2], [y + h / 2]], error, (2, 60))
        ok = (abs(cx - x - w / 2) < w / 2) & (abs(cy - y - h / 2) < h / 2)
        s.scatter(cx[ok], cy[ok], s=7, color="C0")
        s.scatter(cx[~ok], cy[~ok], s=7, color="C7")
s.set(title="60 possible clicks per target (blue: hit, red: miss)", xlim=(0, SCREEN[0]),
      ylim=(SCREEN[1], 120), aspect="equal", xticks=[], yticks=[])

for name, again, zoom, color in settings:
    ax["task"].plot(widths, [task_success(w, again, zoom) for w in widths], color=color, label=name)
ax["task"].plot(SCREENSHOT_WIDTH, now, "ko", ms=8)
ax["task"].set(title="whole task right", xlabel="width of the screenshot (pixels)", ylim=(0, 1.02))
ax["task"].legend(fontsize=8)

sizes = np.linspace(4, 80, 200)
ax["size"].plot(sizes, inside(sizes, real_error(99, SCREENSHOT_WIDTH, False)) ** 2,
                label="square target, no zoom")
for name, _, _, w, h, in_list in TARGETS:
    if POINTING == "xy" or (POINTING == "both" and not in_list):
        error = real_error(min(w, h), SCREENSHOT_WIDTH, ZOOM)
        ax["size"].plot(min(w, h), inside(w, error) * inside(h, error), "o", color="C1")
ax["size"].set(title="one click hits", xlabel="target size (pixels, shorter side)", ylim=(0, 1.02))
ax["size"].legend(loc="lower right")

for target in TARGETS:
    p = hit_chance(target, SCREENSHOT_WIDTH, ZOOM)
    print(f"{target[0]:<13}{target[3]:>4} x {target[4]:<4} hit {p:.0%}")
print(f"whole task right: {now:.1%} (formula), {simulate(rng):.1%} ({RUNS} simulated runs)")
for name, again, zoom, _ in settings:
    print(f"  {name:<30}{task_success(SCREENSHOT_WIDTH, again, zoom):.0%}")
plt.show()
