"""Knowledge graph embeddings: TransE, DistMult, ComplEx, RotatE.

Trains four embedding models on a toy railway with hidden facts and shows which
kind of movement (shift, stretch, turn) can learn which kind of relation.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
RAILWAY = "ring"    # ring (circle line) or line (straight line)
RELATIONS = "all"   # all, pair (order relations + paired), order (order relations only)
DIM = 16            # numbers per entity (even)
EPOCHS = 300
SEED = 22            # decides which facts are hidden
LEARNING_RATE = 0.05

NAMES = ["next", "previous", "two on", "paired", "zone"]
MODELS = ["TransE", "DistMult", "ComplEx", "RotatE"]
KEEP = {"all": [0, 1, 2, 3, 4], "pair": [0, 1, 2, 3], "order": [0, 1, 2]}[RELATIONS]
STATIONS, N = 24, 28   # entities 24..27 are the four zones


def make_graph(rng):
    """All facts (head, relation, tail); a quarter of each relation is hidden for the test."""
    i = np.arange(STATIONS)
    tails = [i + 1, i - 1, i + 2, (i + 12) % STATIONS, STATIONS + i // 6]
    facts, train, test = [], [], []
    for r, t in enumerate(tails):
        if RAILWAY == "ring" and r < 3:
            t = t % STATIONS
        f = np.c_[i, np.full(STATIONS, r), t][(t >= 0) & ((t < STATIONS) | (r == 4))]
        f = rng.permutation(f)
        hidden = round(0.25 * len(f))
        facts.append(f)
        if r in KEEP:
            test.append(f[:hidden])
            train.append(f[hidden:])
    return np.vstack(facts), np.vstack(train), np.vstack(test)


def questions(facts):
    """Every fact asks two questions: (h, r, ?) with sign +1 and (?, r, t) with sign -1."""
    h, r, t = facts.T
    return np.r_[h, t], np.r_[r, r], np.r_[np.ones(len(h)), -np.ones(len(h))], np.r_[t, h]


def as_complex(a):
    return a[:, :DIM // 2] + 1j * a[:, DIM // 2:]


def as_real(z):
    return np.hstack([z.real, z.imag])


class Model:
    def __init__(self, name, rng):
        self.name, self.is_distance = name, name in ("TransE", "RotatE")
        self.E = rng.normal(0, 0.5, (N, DIM))
        self.R = rng.normal(0, 0.5, (len(NAMES), DIM))
        if name == "RotatE":                          # one angle per complex coordinate
            self.R = rng.uniform(-np.pi, np.pi, (len(NAMES), DIM // 2))
        self.weight_penalty = 0.0 if name == "TransE" else 0.1
        self.state = [(p, np.zeros_like(p), np.zeros_like(p)) for p in (self.E, self.R)]
        self.steps = 0

    def relation(self, r):
        return np.exp(1j * self.R[r]) if self.name == "RotatE" else as_complex(self.R[r])

    def move(self, a, r, sign):
        """Move the start point with the relation; sign = -1 goes backwards."""
        if self.name == "TransE":
            return self.E[a] + sign[:, None] * self.R[r]
        if self.name == "DistMult":
            return self.E[a] * self.R[r]
        q = self.relation(r)
        return as_real(as_complex(self.E[a]) * np.where(sign[:, None] > 0, q, q.conj()))

    def scores(self, a, r, sign):
        v = self.move(a, r, sign)
        if self.is_distance:
            return v, -((v[:, None, :] - self.E[None]) ** 2).sum(-1)
        return v, v @ self.E.T

    def train_step(self, a, r, sign, answer):
        v, s = self.scores(a, r, sign)
        p = np.exp(s - s.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        # gradient of the cross-entropy with respect to the scores
        p[np.arange(len(a)), answer] -= 1
        g = p / len(a)
        if self.is_distance:                          # d score / d v = -2 (v - e),  d score / d e = 2 (v - e)
            dv = -2 * (g.sum(1, keepdims=True) * v - g @ self.E)
            dE = 2 * (g.T @ v - g.sum(0)[:, None] * self.E)
        else:
            dv, dE = g @ self.E, g.T @ v
        dR = np.zeros_like(self.R)
        if self.name == "TransE":                     # back through the movement: start point and relation
            back, dr = dv, sign[:, None] * dv
        elif self.name == "DistMult":
            back, dr = dv * self.R[r], dv * self.E[a]
        else:
            q, x, d = self.relation(r), as_complex(self.E[a]), as_complex(dv)
            forward = sign[:, None] > 0
            back = as_real(d * np.where(forward, q.conj(), q))
            dq = np.where(forward, d * x.conj(), d.conj() * x)
            dr = (dq * (1j * q).conj()).real if self.name == "RotatE" else as_real(dq)
        np.add.at(dE, a, back)
        np.add.at(dR, r, dr)
        self.steps += 1
        for (p, m, u), grad in zip(self.state, (dE, dR)):   # Adam
            if not (self.name == "RotatE" and p is self.R):
                grad = grad + 10 * self.weight_penalty / p.size * p
            m += 0.1 * (grad - m)
            u += 0.01 * (grad**2 - u)
            p -= LEARNING_RATE * (m / (1 - 0.9**self.steps)) / (np.sqrt(u / (1 - 0.99**self.steps)) + 1e-8)


def mean_reciprocal_rank(model, test, facts):
    """Filtered: other answers that are also true do not count as mistakes."""
    a, r, sign, answer = questions(test)
    s = model.scores(a, r, sign)[1]
    known = {(x, y, z, w) for x, y, z, w in zip(*questions(facts))}
    ranks = [1 + sum(s[i, e] > s[i, answer[i]] and (a[i], r[i], sign[i], e) not in known for e in range(N))
             for i in range(len(a))]
    return [np.mean(1 / np.array(ranks)[r == k]) if k in KEEP else np.nan for k in range(len(NAMES))]


# --- train all four -----------------------------------------------------
rng = np.random.default_rng(SEED)
facts, train, test = make_graph(rng)
models = [Model(name, rng) for name in MODELS]
for model in models:
    for _ in range(EPOCHS):
        model.train_step(*questions(train))
table = np.array([mean_reciprocal_rank(m, test, facts) for m in models])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["shift", "turn"], ["table", "table"]], figsize=(9, 8), height_ratios=[1.4, 1],
                             layout="constrained")
zone_color = ["C0", "C2", "C3", "C6"]
start = np.arange(STATIONS if RAILWAY == "ring" else STATIONS - 1)
zero, one = np.zeros_like(start), np.ones(len(start))

transe, rotate = models[0], models[3]
center = transe.E[:STATIONS].mean(0)
axes = np.linalg.svd(transe.E[:STATIONS] - center)[2][:2]      # two directions of largest spread
P, Q = (transe.E - center) @ axes.T, (transe.move(start, zero, one) - center) @ axes.T
for i in start:
    ax["shift"].annotate("", Q[i], P[i], arrowprops=dict(arrowstyle="->", color="0.6"))
ax["shift"].set_title("TransE: 'next' is the same shift everywhere")

Z = as_complex(rotate.E)
# the complex coordinate with the largest spread
k = np.argmax((abs(Z[:STATIONS]) ** 2).mean(0))
angle = np.angle(np.exp(1j * rotate.R[0, k]))
for i in start:
    arc = Z[i, k] * np.exp(1j * np.linspace(0, angle, 20))
    ax["turn"].plot(arc.real, arc.imag, color="0.7", lw=0.8)
ax["turn"].plot(0, 0, "k+")
ax["turn"].set_title(f"RotatE, coordinate {k + 1}: 'next' turns by {np.degrees(angle):.0f}°")
for key, xy in [("shift", P), ("turn", np.c_[Z[:, k].real, Z[:, k].imag])]:
    for i in range(N if 4 in KEEP else STATIONS):
        ax[key].plot(*xy[i], "o", ms=6 if i < STATIONS else 10,
                     color=zone_color[i // 6 if i < STATIONS else i - STATIONS])
        ax[key].annotate(str(i + 1) if i < STATIONS else "ABCD"[i - STATIONS], xy[i], (0, 5), fontsize=8,
                         textcoords="offset points", ha="center")
    ax[key].set(xticks=[], yticks=[])
    ax[key].set_aspect("equal", "datalim")
    ax[key].grid(False)

ax["table"].imshow(np.nan_to_num(table), cmap="Blues", vmin=0, vmax=1.3, aspect="auto")
for i, j in np.ndindex(table.shape):
    ax["table"].text(j, i, "–" if np.isnan(table[i, j]) else f"{table[i, j]:.2f}", ha="center", va="center",
                     color="k")
ax["table"].set(xticks=range(5), xticklabels=NAMES, yticks=range(4), yticklabels=MODELS,
                title="mean reciprocal rank on hidden facts (1 = perfect)")
ax["table"].grid(False)

print(f"{len(train)} facts for training, {len(test)} hidden, {EPOCHS} rounds, {DIM} numbers per entity")
print(" " * 10 + "".join(f"{n:>10}" for n in NAMES))
for m, row in zip(models, table):
    print(f"{m.name:<10}" + "".join(f"{v:>10.2f}" for v in row))
plt.show()
