"""Synthetic data & distillation pretraining: learning from a model's output.

A student counts words in texts written by an imperfect teacher, or reads the
teacher's probabilities directly. Its distance from the truth is measured.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MISTAKES = 0.2       # share of wrong answers the teacher gives (0 to 0.5)
CHECK = 0.0          # share of the wrong answers removed from its texts (0 to 1)
REAL = 1000          # real tokens the student also reads (0 to 100000)
SYNTHETIC = 3162     # synthetic tokens for the lower plot (10 to 100000)
COVER = "even"       # the teacher writes about topics "even" or "web" (as common as on the web)
TOPIC = 12           # topic shown in the lower plot, 1 = most common on the web (1 to 60)
SEED = 1

TOPICS, RIGHT, WRONG = 60, 8, 3      # 8 right answers and 3 typical mistakes per topic
WORDS = RIGHT + WRONG
SMOOTHING = 0.2                      # the student starts with a small count for every answer

# --- the world: true answers, and a teacher with built-in mistakes ----------
world = np.random.default_rng(7)
truth = world.gamma(.8, size=(TOPICS, RIGHT)) + 1e-3
truth = np.c_[-np.sort(-truth / truth.sum(1, keepdims=True), axis=1), np.zeros((TOPICS, WRONG))]
web = 1 / np.arange(1, TOPICS + 1)
web /= web.sum()                     # few common topics, many rare ones
taste = truth * np.exp(world.normal(0, .35, truth.shape))        # the teacher prefers some right answers
slips = np.c_[np.zeros((TOPICS, RIGHT)), world.dirichlet([1] * WRONG, TOPICS)]
teacher = (1 - MISTAKES) * taste / taste.sum(1, keepdims=True) + MISTAKES * slips

checked = teacher.copy()
checked[:, RIGHT:] *= 1 - CHECK
checked /= checked.sum(1, keepdims=True)


# --- training: count what you read ------------------------------------------
def read(topics, answers_of, rng):
    """One answer for each topic, drawn from that topic's row of probabilities."""
    u = rng.random(len(topics))[:, None]
    return np.minimum((u > answers_of[topics].cumsum(1)).sum(1), WORDS - 1)


def student(counts):
    p = counts + SMOOTHING
    return p / p.sum(1, keepdims=True)


def distance(q):
    """KL divergence from the truth, averaged over all topics (an exam that covers everything)."""
    ratio = np.where(truth > 0, truth, 1) / np.where(truth > 0, q, 1)      # only right answers count
    return (truth * np.log(ratio)).sum(1).mean()


rng = np.random.default_rng(SEED)
real_counts = np.zeros((TOPICS, WORDS))
topics = rng.choice(TOPICS, REAL, p=web)
np.add.at(real_counts, (topics, read(topics, truth, rng)), 1)

amounts = np.round(10 ** np.arange(1, 5.01, .25)).astype(int)
topics = rng.choice(TOPICS, amounts[-1], p=web if COVER == "web" else None)
answers = read(topics, checked, rng)


def train(amount):
    """The two students after `amount` synthetic tokens: from texts, and from probabilities."""
    texts, soft = real_counts.copy(), real_counts.copy()
    np.add.at(texts, (topics[:amount], answers[:amount]), 1)
    soft += np.bincount(topics[:amount], minlength=TOPICS)[:, None] * teacher
    return student(texts), student(soft)


curves = np.array([[distance(q) for q in train(a)] for a in amounts])
from_texts, from_probabilities = train(SYNTHETIC)

# --- draw ---------------------------------------------------------------
fig, (top, low) = plt.subplots(2, 1, figsize=(8.5, 7), layout="constrained")
top.loglog(amounts, curves[:, 0], "o-", ms=3, label="student: teacher's texts")
top.loglog(amounts, curves[:, 1], "o-", ms=3, color="C6", label="student: teacher's probabilities")
top.axhline(distance(teacher), color="C3", ls="--", label="the teacher itself")
top.axhline(distance(student(real_counts)), color="0.5", ls=":", label="student: real tokens only")
top.axvline(SYNTHETIC, color="k", ls=":", lw=1)
ticks = [t for t in (.003, .01, .03, .1, .2, .3, .5, 1) if top.get_ylim()[0] < t < top.get_ylim()[1]]
top.set_yticks(ticks, ticks)
top.minorticks_off()
top.set(xlabel="synthetic tokens read", ylabel="distance from the truth (KL)")
top.legend()

names = [f"right {i + 1}" for i in range(RIGHT)] + [f"wrong {i + 1}" for i in range(WRONG)]
bars = [("truth", truth, "0.6"), ("teacher", teacher, "C3"), ("student: texts", from_texts, "C0"),
        ("student: probabilities", from_probabilities, "C6")]
for j, (name, p, color) in enumerate(bars):
    low.bar(np.arange(WORDS) + (j - 1.5) * .2, p[TOPIC - 1], .19, color=color, label=name)
low.axvspan(RIGHT - .5, WORDS - .5, color="C7", alpha=.1)
low.set_xticks(range(WORDS), names)
low.set(title=f"topic {TOPIC} after {SYNTHETIC} synthetic tokens", ylabel="probability")
low.legend()

print(f"mistakes in the texts after the check  {MISTAKES * (1 - CHECK) / (1 - MISTAKES * CHECK):.1%}")
for name, q in [("teacher", teacher), ("real tokens only", student(real_counts)),
                ("student from texts", from_texts), ("student from probabilities", from_probabilities)]:
    print(f"{name:<28} KL {distance(q):.3f}   wrong answers {q[:, RIGHT:].sum(1).mean():.0%}")
best = curves.argmin(0)
print(f"lowest KL: texts {curves[best[0], 0]:.3f} at {amounts[best[0]]} tokens, "
      f"probabilities {curves[best[1], 1]:.3f} at {amounts[best[1]]} tokens")
plt.show()
