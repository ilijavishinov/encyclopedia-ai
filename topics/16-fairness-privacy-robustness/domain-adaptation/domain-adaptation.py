"""Domain adaptation: from one world to another without new labels.

A tumour detector is trained in hospital A and used in hospital B, whose scanner makes every picture
brighter. Compares doing nothing, CORAL and domain-adversarial training (DANN).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EXTRA_BRIGHTNESS = 2.0   # how much brighter hospital B's pictures are
TUMOUR_SHARE_B = 0.5     # share of tumours in hospital B (it is 50% in A)
LAMBDA = 1.0             # strength of the alignment in DANN
SEED = 1
PEOPLE, STEPS, HALF_BATCH, LEARNING_RATE = 300, 800, 32, 0.01

rng = np.random.default_rng(SEED)


def hospital(n, tumour_share, extra):
    """Rows (size, brightness) and labels (1 = tumour)."""
    y = (rng.random(n) < tumour_share).astype(int)
    X = np.where(y[:, None] == 1, 1, -1) * [0.7, 0.72] + rng.normal(0, 0.45, (n, 2))
    return X + [0, extra], y


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class Net:
    """Small network with tanh layers, backpropagation and Adam. The last layer is linear if asked."""

    def __init__(self, *sizes, linear_end):
        self.W = [rng.normal(0, np.sqrt(1 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.m, self.v = [[np.zeros_like(p) for p in self.W + self.b] for _ in range(2)]
        self.linear_end, self.t = linear_end, 0

    def forward(self, X):
        self.layers = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = self.layers[-1] @ W + b
            self.layers.append(z if self.linear_end and i == len(self.W) - 1 else np.tanh(z))
        return self.layers[-1]

    def backward(self, d):
        """d = gradient of the loss at the output. Stores the weight gradients, returns the one at the input."""
        gW, gb = [], []
        for i in reversed(range(len(self.W))):
            if not (self.linear_end and i == len(self.W) - 1):
                d = d * (1 - self.layers[i + 1]**2)
            gW.insert(0, self.layers[i].T @ d)
            gb.insert(0, d.sum(axis=0))
            d = d @ self.W[i].T
        self.grads = gW + gb
        return d

    def step(self, rate):
        self.t += 1
        for p, g, m, v in zip(self.W + self.b, self.grads, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g**2 - v)
            p -= rate * m / (1 - 0.9**self.t) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)


def train(strength):
    """DANN. strength = 0 is ordinary training on hospital A."""
    features, label_head = Net(2, 16, 2, linear_end=False), Net(2, 1, linear_end=True)
    domain_head = Net(2, 16, 1, linear_end=True)
    is_b = np.repeat([0, 1], HALF_BATCH)[:, None]
    for t in range(STEPS):
        a, b = rng.integers(0, PEOPLE, (2, HALF_BATCH))
        h = features.forward(np.vstack([XA[a], XB[b]]))
        progress = t / STEPS
        lam = strength * (2 / (1 + np.exp(-10 * progress)) - 1)     # starts at 0, grows to full strength
        g_label = label_head.backward(sigmoid(label_head.forward(h[:HALF_BATCH])) - yA[a][:, None])
        g_domain = domain_head.backward(sigmoid(domain_head.forward(h)) - is_b)
        g = -lam * g_domain                             # the gradient reversal
        g[:HALF_BATCH] += g_label                       # labels exist only in hospital A
        features.backward(g)
        for net in (features, label_head, domain_head):
            net.step(LEARNING_RATE / (1 + 10 * progress)**0.75)
    says_b = [domain_head.forward(features.forward(X)) > 0 for X in (XA, XB)]
    guess = (np.mean(~says_b[0]) + np.mean(says_b[1])) / 2
    return (lambda X: label_head.forward(features.forward(X))[:, 0]), features.forward, guess


def fit_line(X, y):
    w = np.linalg.lstsq(np.c_[np.ones(len(X)), X], 2 * y - 1, rcond=None)[0]
    return lambda P: w[0] + P @ w[1:]


def power(C, p):
    values, vectors = np.linalg.eigh(C)
    return vectors * values**p @ vectors.T


def coral(X, target):
    """Give the source data the mean and the covariance of the target."""
    return (X - X.mean(0)) @ power(np.cov(X.T), -0.5) @ power(np.cov(target.T), 0.5) + target.mean(0)


# --- compute ------------------------------------------------------------
XA, yA = hospital(PEOPLE, 0.5, 0)
XB, yB = hospital(PEOPLE, TUMOUR_SHARE_B, EXTRA_BRIGHTNESS)         # yB is only used to measure
X_test, y_test = hospital(4000, TUMOUR_SHARE_B, EXTRA_BRIGHTNESS)
nothing, nothing_features, nothing_guess = train(0)
dann, dann_features, dann_guess = train(LAMBDA)
moved = coral(XA, XB)
models = {"source only": nothing, "CORAL": fit_line(moved, yA), f"DANN, λ = {LAMBDA:g}": dann}
with_labels = fit_line(XB, yB)


def accuracy(model):
    return np.mean((model(X_test) > 0) == y_test)


# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6), layout="constrained")
g1, g2 = np.meshgrid(np.linspace(-2.3, 2.3, 120), np.linspace(-2.4, 2.4 + EXTRA_BRIGHTNESS, 120))
grid = np.c_[g1.ravel(), g2.ravel()]
colors = np.array(["C0", "C1"])
views = [(nothing_features(XA), nothing_features(XB), "features without adaptation"),
         (moved, XB, "source data moved onto B"), (dann_features(XA), dann_features(XB), "features after DANN")]
for k, (name, model) in enumerate(models.items()):
    top, bottom = axes[:, k]
    z = model(grid).reshape(g1.shape)
    top.contourf(g1, g2, z > 0, levels=[-0.5, 0.5, 1.5], colors=["C0", "C1"], alpha=0.15)
    top.contour(g1, g2, z, levels=[0], colors="k", linewidths=2)
    top.scatter(*XA.T, s=9, c=colors[yA])
    top.scatter(*XB.T, s=14, c="0.35", marker="x", lw=0.9)
    top.set(title=f"{name}: {accuracy(model):.0%} right in B", xlabel="size", ylabel="brightness")
    inner_a, inner_b, title = views[k]
    bottom.scatter(*inner_b.T, s=16, c=colors[yB], marker="x", lw=0.9, label="hospital B (true class)")
    bottom.scatter(*inner_a.T, s=9, c=colors[yA], label="hospital A")
    bottom.set(title=title)
axes[1, 0].legend(fontsize=8)

print(f"accuracy in hospital B (extra brightness {EXTRA_BRIGHTNESS:g}, {TUMOUR_SHARE_B:.0%} tumours)")
for name, model in models.items():
    print(f"  {name:<16}{accuracy(model):>6.1%}")
print(f"  {'labels from B':<16}{accuracy(with_labels):>6.1%}")
print(f"domain guessed right: {nothing_guess:.0%} without adaptation, {dann_guess:.0%} with DANN")
plt.show()
