"""Weak-to-strong generalization: a flexible student trained on a weak teacher's labels.

A toy 2-D concept, a simulated weak teacher (random or systematic mistakes) and a kernel logistic-regression
student. We measure how much of the gap to the strong ceiling the student recovers (PGR), with and without
the auxiliary confidence loss.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---
ACC = 0.75          # teacher accuracy, 0.6 .. 0.95
KIND = "random"     # "random" (coin-flip mistakes) or "systematic" (boundary shifted up)
WIDTH = 0.30        # student kernel width, 0.06 .. 0.6 (small = more flexible)
ALPHA = 0.5         # confidence-loss weight, 0 .. 0.9 (the plot compares it with alpha = 0)
SEED = 1
N, EPOCHS, LR, GRID = 200, 600, 0.05, 40


def margin(P):                       # the true concept: label 1 above the wavy line
    return P[:, 1] - 0.45 * np.sin(2.6 * P[:, 0]) - 0.1


def kernel(A, B):
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * WIDTH ** 2))


def train(KX, KG, labels, alpha, wrong, yweak):
    """Kernel logistic regression with Adam; target = (1-a)*weak label + a*hardened own prediction."""
    a, b = np.zeros(N), 0.0
    m, v = np.zeros(N + 1), np.zeros(N + 1)
    hist = []
    for e in range(EPOCHS):
        p = 1 / (1 + np.exp(-(KX @ a + b)))
        al = alpha * min(1.0, e / (0.2 * EPOCHS))          # warm-up over the first 20% of training
        t = np.sort(p)[int((1 - labels.mean()) * N)]       # keep the weak labels' share of class 1
        target = (1 - al) * labels + al * (p > t)
        gz = (p - target) / N
        g = np.append(KX.T @ gz, gz.sum())
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g ** 2
        step = LR * (m / (1 - 0.9 ** (e + 1))) / (np.sqrt(v / (1 - 0.999 ** (e + 1))) + 1e-8)
        a, b = a - step[:N], b - step[N]
        if (e + 1) % 10 == 0:
            acc = np.mean(((KG @ a + b) > 0) == (margin(G) > 0))
            copied = np.mean(((KX @ a + b) > 0)[wrong] == yweak[wrong]) if wrong.any() else 0.0
            hist.append((e + 1, acc, copied))
    return a, b, np.array(hist)


rng = np.random.default_rng(SEED)
X = rng.uniform(-1, 1, (N, 2))
ytrue = (margin(X) > 0).astype(float)
c = (np.arange(GRID) + 0.5) / GRID * 2 - 1
G = np.array([[x, y] for y in c for x in c])               # test grid, labelled by the truth
if KIND == "random":
    yweak = ytrue.copy()
    flip = rng.choice(N, int(round((1 - ACC) * N)), replace=False)
    yweak[flip] = 1 - yweak[flip]
    teacher = ACC                                          # coin-flip mistakes: accuracy ACC on any input
else:
    yweak = (margin(X) > 2 * (1 - ACC)).astype(float)
    teacher = np.mean((margin(G) > 2 * (1 - ACC)) == (margin(G) > 0))
wrong = yweak != ytrue

KX, KG = kernel(X, X), kernel(G, X)
_, _, hc = train(KX, KG, ytrue, 0.0, wrong, yweak)
ceiling = hc[-1, 1]
runs = {a: train(KX, KG, yweak, a, wrong, yweak) for a in (0.0, ALPHA)}
pgr = lambda acc: (acc - teacher) / (ceiling - teacher)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
xs = np.linspace(-1, 1, 200)
for ax, al in zip(axes[:2], runs):
    a, b, h = runs[al]
    z = (KG @ a + b).reshape(GRID, GRID)
    ax.contourf(c, c, z > 0, levels=[-0.5, 0.5, 1.5], colors=["C0", "C1"], alpha=0.18)
    ax.contour(c, c, z, levels=[0], colors="k", linewidths=1.8)
    ax.plot(xs, 0.45 * np.sin(2.6 * xs) + 0.1, "--", color="C2", lw=2, label="true boundary")
    ax.scatter(*X[yweak == 0].T, s=14, color="C0", label="weak label 0")
    ax.scatter(*X[yweak == 1].T, s=14, color="C1", label="weak label 1")
    ax.scatter(*X[wrong].T, s=40, facecolors="none", edgecolors="k", lw=1.2, label="wrong weak label")
    ax.set(title=f"alpha = {al}: accuracy {h[-1, 1]:.1%}, PGR {pgr(h[-1, 1]):.0%}", xlabel="x1", ylabel="x2",
           xlim=(-1, 1), ylim=(-1, 1), aspect="equal")
    ax.grid(False)
axes[0].legend(loc="upper left", fontsize=7, framealpha=0.9)
ax = axes[2]
for k, al in enumerate(runs):
    h = runs[al][2]
    ax.plot(h[:, 0], h[:, 1], color=f"C{k}", lw=2, label=f"student, alpha = {al}")
ax.axhline(teacher, color="C3", ls="--", label="weak teacher")
ax.axhline(ceiling, color="C2", ls="--", label="strong ceiling")
ax.set(xlabel="training epoch", ylabel="accuracy on the truth", ylim=(0.5, 1), title="accuracy during training")
ax.legend(fontsize=8)

print(f"weak teacher {teacher:.1%}, strong ceiling {ceiling:.1%}")
for al, (_, _, h) in runs.items():
    best = h[:, 1].max()
    print(f"alpha {al}: student {h[-1, 1]:.1%} (PGR {pgr(h[-1, 1]):.0%}), best epoch {best:.1%} "
          f"(PGR {pgr(best):.0%}), copies {h[-1, 2]:.0%} of the teacher's mistakes")
plt.show()
