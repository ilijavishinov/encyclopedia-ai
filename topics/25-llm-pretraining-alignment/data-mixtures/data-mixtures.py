"""Data mixtures & training stages: how much web, code and math?

A linear model with 200 skills is trained on mixtures of three domains. The
losses are computed exactly and the best mixture is searched in a triangle.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TRAINING = 316                 # length of the training, relative (10 to 3000)
MIX = [0.85, 0.10, 0.05]       # your mixture: web, code, math
AIM = "equal"                  # equal, web, code, worst
SPECIAL_SHARE = 0.0            # share of the special phase (0 to 0.5)
SPECIAL_WHEN = "end"           # end, start, mixed
TEST_RUNS = 24                 # small runs for the regression; each reads 30 times less
SEED = 4

DOMAINS = ["web", "code", "math"]
SPECIAL = np.array([0.1, 0.5, 0.4])
AIMS = {"equal": lambda l: l.mean(-1), "web": lambda l: l @ [.7, .15, .15],
        "code": lambda l: l @ [.2, .6, .2], "worst": lambda l: l.max(-1)}
aim = AIMS[AIM]

# --- how strongly each domain uses each skill ------------------------------
#            general  web  code  math  code+math      (five groups of 40 skills)
USE = np.array([[1.0, 1.0, .02, .02, .05],
                [0.5, .03, 0.8, .03, 0.5],
                [0.4, .03, .03, 0.6, 0.6]])
h = (USE[:, :, None] * np.arange(1, 41.) ** -1.5).reshape(3, -1)
goal = np.ones((3, 5))
goal[:, 0] = [1, .6, 1.3]                                     # the domains disagree about the general skills
goal = np.repeat(goal, 40, axis=1)
start_loss = (h * goal**2).sum(1)


def advance(w, mix, t):
    """Gradient descent on the mixture, solved exactly: every skill approaches its target exponentially."""
    speed = mix @ h
    target = mix @ (h * goal) / speed
    return target + (w - target) * np.exp(-speed * t)


def phases(mix, length):
    mix, f = np.asarray(mix, float), SPECIAL_SHARE
    if f == 0:
        return [(mix, length)]
    if SPECIAL_WHEN == "mixed":
        return [(mix * (1 - f) + SPECIAL * f, length)]
    parts = [(mix, length * (1 - f)), (SPECIAL, length * f)]
    return parts if SPECIAL_WHEN == "end" else parts[::-1]


def losses(w):
    return (h * (w - goal) ** 2).sum(1) / start_loss


def train(mix, length=TRAINING):
    w = np.zeros(h.shape[1])
    for m, t in phases(mix, length):
        w = advance(w, m, t)
    return losses(w)


# --- try every mixture, then predict the best one from small runs ------------
grid = np.array([(i, j, 25 - i - j) for i in range(26) for j in range(26 - i)]) / 25
value = aim(np.array([train(m) for m in grid]))
best = grid[value.argmin()]


def terms(m):
    web, code = m[:, 0], m[:, 1]
    return np.c_[np.ones(len(m)), web, code, web**2, code**2, web * code]


small = np.random.default_rng(SEED).dirichlet([1, 1, 1], TEST_RUNS)
small_loss = aim(np.array([train(m, TRAINING / 30) for m in small]))
coefficients = np.linalg.lstsq(terms(small), np.log(small_loss), rcond=None)[0]
predicted = grid[(terms(grid) @ coefficients).argmin()]

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")


def corner(m):
    m = np.atleast_2d(m)
    return m[:, 1] + m[:, 2] / 2, m[:, 2] * np.sqrt(3) / 2


image = left.tricontourf(*corner(grid), np.log10(value), levels=20, cmap="Blues_r")
left.plot(*corner(small), "o", ms=4, color="C3", label="small test runs")
left.plot(*corner(predicted), "o", ms=13, mfc="none", mew=2, color="C3", label="predicted best")
left.plot(*corner(best), "x", ms=10, mew=3, color="C7", label="best mixture")
left.plot(*corner(MIX), "o", ms=9, color="C6", label="your mixture")
for name, (x, y) in zip(DOMAINS, [(-.02, -.06), (1.02, -.06), (.5, .9)]):
    left.text(x, y, f"100% {name}", ha="center")
left.set(aspect="equal", ylim=(-.1, .95), title=f"loss for the goal '{AIM}'")
left.axis("off")
left.legend(loc="upper right", bbox_to_anchor=(1.12, 1))
fig.colorbar(image, ax=left, shrink=.6, label="log₁₀ loss")

w, progress, curve = np.zeros(h.shape[1]), [0.0], [losses(np.zeros(h.shape[1]))]
for m, t in phases(MIX, TRAINING):
    for _ in range(40):
        w = advance(w, m, t / 40)
        progress.append(progress[-1] + t / 40 / TRAINING * 100)
        curve.append(losses(w))
for d, name in enumerate(DOMAINS):
    right.semilogy(progress, np.array(curve)[:, d], color=f"C{d}", lw=2, label=f"loss on {name}")
if SPECIAL_SHARE and SPECIAL_WHEN != "mixed":
    f = 100 * SPECIAL_SHARE
    right.axvspan(*((100 - f, 100) if SPECIAL_WHEN == "end" else (0, f)), color="C3", alpha=.2, label="special phase")
right.set(title="your mixture during training", xlabel="progress (%)", ylabel="loss (start = 1)")
right.legend()

for name, m in [("your mixture", MIX), ("equal thirds", [1 / 3] * 3), ("best mixture", best), ("predicted best", predicted)]:
    print(f"{name:<15} {' / '.join(f'{x:4.0%}' for x in m)}   loss web/code/math "
          f"{' / '.join(f'{x:.4f}' for x in train(m))}   goal {aim(train(m)):.4f}")
plt.show()
