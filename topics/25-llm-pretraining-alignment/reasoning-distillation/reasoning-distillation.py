"""Distilling reasoning.

A small student learns to add digits modulo 10 from a teacher in four ways:
final answers only, polished solutions, full traces with self-corrections, and
the teacher's comments on the student's own attempts (on-policy).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TRAINING_PROBLEMS = 200        # 10 to 3000
STUDENT_KNOWLEDGE = 0.4        # the student's accuracy per step before training
TEST_DIGITS = 6
TEACHER_ERROR = 0.04           # teacher: errors per step
FILTER = True                  # keep only teacher traces with the right final answer
SEED = 4

TRAIN_DIGITS, MAX_DIGITS = 6, 40
TEACHER_REPAIR = 0.6           # chance per step that the teacher notices and repairs a wrong sum
PRIOR = 3                      # weight of the student's earlier knowledge, in observations
SIZES = [10, 20, 50, 100, 200, 500, 1000, 2000, 3000]
COLORS = {"answers only": "C1", "polished solutions": "C3", "full traces": "C0", "on-policy": "C2"}
# [sum so far, digit] -> one-hot next sum
RIGHT = np.eye(10)[np.add.outer(np.arange(10), np.arange(10)) % 10]
SOFT_LABEL = np.where(RIGHT == 1, 1 - TEACHER_ERROR, TEACHER_ERROR / 9)     # the teacher's probabilities


class Student:
    """A table of next-step probabilities plus one habit: repairing a wrong intermediate sum."""

    def __init__(self):
        q = STUDENT_KNOWLEDGE
        self.counts = PRIOR * np.where(RIGHT == 1, q, (1 - q) / 9)
        self.repairs, self.wrong_sums = PRIOR * 0.02, PRIOR

    def steps(self):
        return self.counts / self.counts.sum(-1, keepdims=True), self.repairs / self.wrong_sums

    def learn_from_steps(self, trace, teacher_comments=False):
        """Imitate the steps as written, errors included, or move toward the teacher's own probabilities."""
        for s, d, result, repaired in trace:
            self.counts[s, d] += SOFT_LABEL[s, d] if teacher_comments else np.eye(10)[result]
            if repaired is not None:
                self.wrong_sums += 1
                self.repairs += TEACHER_REPAIR if teacher_comments else repaired

    def learn_from_answer(self, digits, answer):
        """Expectation-maximisation: weigh possible intermediate sums by how well they explain the answer."""
        P = self.steps()[0][:, digits]           # [sum, position, next sum]
        forward, backward = [np.eye(10)[0]], [np.eye(10)[answer]]
        for t in range(len(digits)):
            forward.append(forward[-1] @ P[:, t])
            backward.insert(0, P[:, -1 - t] @ backward[0])
        for t, d in enumerate(digits):
            self.counts[:, d] += forward[t][:, None] * P[:, t] * backward[t + 1] / forward[-1][answer]


def write(digits, next_sum, repair):
    """Returns the steps (sum so far, digit, result, repaired?) and whether the solution ends right."""
    held, true, trace = 0, 0, []
    for d in digits:
        result, true, repaired = next_sum(held, d), (true + d) % 10, None
        if result != true:
            repaired = rng.random() < repair
        trace.append((held, d, result, repaired))
        held = true if repaired else result
    return trace, held == true


def teacher_step(s, d):
    return (s + d + (rng.integers(1, 10) if rng.random() < TEACHER_ERROR else 0)) % 10


def student_step(s, d):
    return rng.choice(10, p=students["on-policy"].steps()[0][s, d])


def accuracy(steps, repair):
    """Exact chance of holding the right sum after 0, 1, ... MAX_DIGITS digits."""
    joint, out = np.zeros((10, 10)), [1.0]                                # [true sum, sum held by the model]
    joint[0, 0] = 1
    for _ in range(MAX_DIGITS):
        new = np.zeros((10, 10))
        for d in range(10):
            new += np.roll(joint @ steps[:, d], d, axis=0) / 10
        off = new * (1 - np.eye(10))
        joint = new - repair * off + np.diag(repair * off.sum(1))
        out.append(np.trace(joint))
    return np.array(out)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
students = {name: Student() for name in COLORS}
by_size = {name: [] for name in COLORS}
for i in range(1, max(max(SIZES), TRAINING_PROBLEMS) + 1):
    digits = rng.integers(0, 10, TRAIN_DIGITS)
    trace, ok = write(digits, teacher_step, TEACHER_REPAIR)
    while FILTER and not ok:
        trace, ok = write(digits, teacher_step, TEACHER_REPAIR)
    students["full traces"].learn_from_steps(trace)
    sums = np.append(0, np.cumsum(digits)) % 10
    np.add.at(students["polished solutions"].counts, (sums[:-1], digits, sums[1:]), 1)
    students["answers only"].learn_from_answer(digits, sums[-1])
    trace, _ = write(digits, student_step, students["on-policy"].steps()[1])
    students["on-policy"].learn_from_steps(trace, teacher_comments=True)
    if i in SIZES:
        for name, student in students.items():
            by_size[name].append(accuracy(*student.steps())[TEST_DIGITS])
    if i == TRAINING_PROBLEMS:
        final = {name: student.steps() for name, student in students.items()}
by_length = {name: accuracy(*steps) for name, steps in final.items()}
teacher = accuracy(SOFT_LABEL, TEACHER_REPAIR)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["size", "size"], ["length", "table"]], figsize=(10, 8), layout="constrained")
lengths = range(1, MAX_DIGITS + 1)
for name, color in COLORS.items():
    ax["size"].plot(SIZES, by_size[name], "o-", color=color, label=name)
    ax["length"].plot(lengths, by_length[name][1:], color=color)
ax["size"].axhline(teacher[TEST_DIGITS], color="k", ls="--", lw=1, label="teacher")
ax["size"].axvline(TRAINING_PROBLEMS, color="0.6", ls=":")
ax["size"].set(xscale="log", title=f"right on problems with {TEST_DIGITS} digits", xlabel="training problems",
               ylim=(0, 1.03))
ax["size"].legend(ncols=2)
ax["length"].plot(lengths, teacher[1:], "k--", lw=1)
ax["length"].axvline(TEST_DIGITS, color="0.6", ls=":")
ax["length"].set(title=f"after {TRAINING_PROBLEMS} training problems", xlabel="digits (steps)",
                 ylim=(0, 1.03))
table = (final["full traces"][0] * RIGHT).sum(-1)
image = ax["table"].imshow(table, vmin=0, vmax=1, cmap="Blues")
ax["table"].set(title="full traces: accuracy of each step", xlabel="next digit", ylabel="sum so far",
                xticks=range(10), yticks=range(10))
ax["table"].grid(False)
fig.colorbar(image, ax=ax["table"], shrink=0.8)

print(f"{'student trained on':<22}{TEST_DIGITS:>3} digits{MAX_DIGITS:>6} digits{'repairs a wrong sum':>22}")
for name, (_, repair) in final.items():
    print(f"{name:<22}{by_length[name][TEST_DIGITS]:>10.0%}{by_length[name][-1]:>13.0%}{repair:>22.0%}")
print(f"{'(teacher)':<22}{teacher[TEST_DIGITS]:>10.0%}{teacher[-1]:>13.0%}{TEACHER_REPAIR:>22.0%}")
plt.show()
