"""Self-distillation (DINO): a student learns from a slow copy of itself.

Unlabelled points are sorted into "prototypes". Centring and sharpening of the
teacher's output keep the pair from agreeing on one trivial answer.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TEACHER_TEMPERATURE = 0.04   # 0.02 (very sharp) to 0.3 (flat)
CENTRING = True              # subtract the running mean of the teacher's outputs
TEACHER_MOMENTUM = 0.99      # 0.9 (almost a copy of the student) to 0.999 (very slow)
NOISE = 0.25                 # augmentation: a view is the point plus this much noise, 0.05 to 0.6
STEPS = 1500
SEED = 2

STUDENT_TEMPERATURE = 0.1
LEARNING_RATE = 0.005
K, CLUMPS, BATCH = 8, 6, 32  # prototypes (outputs of the networks), clumps in the data, points per step
rng = np.random.default_rng(SEED)


def softmax(logits):
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def entropy(p):
    return -(p * np.log(p.clip(1e-12))).sum(-1)


def network(w, X):
    """2 inputs, 32 tanh neurons, K raw scores."""
    H = np.tanh(X @ w[0] + w[1])
    return H, H @ w[2] + w[3]


def teacher_probabilities(scores):
    """Centring stops one prototype from winning everywhere; the low temperature demands a clear choice."""
    return softmax((scores - (center if CENTRING else 0)) / TEACHER_TEMPERATURE)


# --- train --------------------------------------------------------------
clump = np.arange(300) % CLUMPS
angle = 2 * np.pi * clump / CLUMPS
data = 1.1 * np.c_[np.cos(angle), np.sin(angle)] + rng.normal(0, 0.14, (300, 2))

student = [rng.normal(0, 2**-0.5, (2, 32)), np.zeros(32), rng.normal(0, 32**-0.5, (32, K)), np.zeros(K)]
teacher = [w.copy() for w in student]
m, v = [0 * w for w in student], [0 * w for w in student]
center = np.zeros(K)
history = []
for step in range(1, STEPS + 1):
    points = data[rng.integers(0, 300, BATCH)]
    view1, view2 = [points + rng.normal(0, NOISE, (BATCH, 2)) for _ in range(2)]
    X_student, X_teacher = np.r_[view1, view2], np.r_[view2, view1]      # each looks at the other view

    _, teacher_scores = network(teacher, X_teacher)
    target = teacher_probabilities(teacher_scores)
    H, scores = network(student, X_student)
    dZ = (softmax(scores / STUDENT_TEMPERATURE) - target) / STUDENT_TEMPERATURE / len(H)   # cross-entropy
    dH = dZ @ student[2].T * (1 - H**2)
    for w, g, mi, vi in zip(student, [X_student.T @ dH, dH.sum(0), H.T @ dZ, dZ.sum(0)], m, v):      # Adam
        mi += 0.1 * (g - mi)
        vi += 0.001 * (g**2 - vi)
        w -= LEARNING_RATE * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)

    for slow, fast in zip(teacher, student):             # the teacher gets no gradient, it trails behind
        slow += (1 - TEACHER_MOMENTUM) * (fast - slow)
    center = 0.9 * center + 0.1 * teacher_scores.mean(0)
    if step % 10 == 0:
        P = teacher_probabilities(network(teacher, data)[1])
        history.append((entropy(P.mean(0)), entropy(P).mean()))

usage = P.mean(0)
favourite = [np.bincount(P[clump == c].argmax(1), minlength=K).argmax() for c in range(CLUMPS)]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["plane", "plane"], ["usage", "entropy"]], figsize=(9, 8.5),
                             height_ratios=[1.7, 1], layout="constrained")
x, y = np.meshgrid(np.linspace(-2, 2, 260), np.linspace(-1.7, 1.7, 220))
p = teacher_probabilities(network(teacher, np.c_[x.ravel(), y.ravel()])[1])
colors = np.array([plt.matplotlib.colors.to_rgb(f"C{k}") for k in range(K)])
confidence = (p.max(1, keepdims=True) - 1 / K) / (1 - 1 / K)
strength = 0.15 + 0.6 * confidence                       # pale background = the teacher is unsure
picture = 1 - strength + strength * colors[p.argmax(1)]
ax["plane"].imshow(picture.reshape(*x.shape, 3), origin="lower", extent=(-2, 2, -1.7, 1.7))
ax["plane"].plot(*data.T, "k.", ms=4, label="unlabelled data")
ax["plane"].set(title="the teacher's prototype at each place (pale = unsure)", xlabel="x1", ylabel="x2")
ax["plane"].grid(False)
ax["plane"].legend(loc="upper right")
ax["usage"].bar(range(1, K + 1), usage, 0.75, color=colors)
ax["usage"].axhline(1 / K, color="k", lw=1, ls="--", label="uniform 1/K")
ax["usage"].set(title="how often each prototype is used", xlabel="prototype",
                ylabel="mean probability", ylim=(0, 1))
ax["usage"].legend()
at = np.arange(10, STEPS + 1, 10)
ax["entropy"].plot(at, [h[0] for h in history], label="entropy of the mean output")
ax["entropy"].plot(at, [h[1] for h in history], "--", label="mean entropy of one output")
ax["entropy"].axhline(np.log(K), color="k", lw=1, ls=":", label="log K")
ax["entropy"].set(title="collapse check", xlabel="step", ylabel="entropy (nats)", ylim=(0, 3))
ax["entropy"].legend(loc="upper right", ncols=2)

print(f"usage entropy H(mean)            {history[-1][0]:.2f}", end="")
print(f"   (log {CLUMPS} = {np.log(CLUMPS):.2f}, log K = {np.log(K):.2f})")
print(f"per-sample entropy               {history[-1][1]:.2f}")
print(f"prototypes in use (> 2%)         {(usage > 0.02).sum()} of {K}")
print(f"clumps with distinct prototypes  {len(set(favourite))} of {CLUMPS}")
plt.show()
