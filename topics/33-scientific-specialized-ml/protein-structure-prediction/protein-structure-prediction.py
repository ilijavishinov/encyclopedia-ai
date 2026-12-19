"""From an alignment to a shape: co-evolution, contacts, folding.

A toy three-helix bundle defines which positions touch. Sequences are sampled from a coupling
model, the contacts are read back out of them, and a chain is folded to satisfy those contacts.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SEQUENCES = 500           # depth of the alignment; try 32
DIRECT = True             # True: inverse covariance (the direct part). False: plain correlation
COUPLING = 0.6            # how strongly contacting positions pull on each other
TAKE = 1.5                # contacts used for folding, as a multiple of the chain length
SEED = 1
LENGTH, SEP, CUT, BOND, PUSH, SWEEPS, RESTARTS = 36, 5, 8.0, 3.8, 4.0, 25, 4


def bundle():
    """The true shape: three helices of ten residues, joined by short loops."""
    axis, point = [(0, 0), (9.5, 0), (4.75, 8.2)], []
    for h, (cx, cy) in enumerate(axis):
        up = -1 if h == 1 else 1
        for i in range(10):
            t = i * 1.75
            point.append((cx + 2.3 * np.cos(t), cy + 2.3 * np.sin(t), up * (i * 1.5 - 7)))
        if h < 2:
            a, b = np.array(axis[h]), np.array(axis[h + 1])
            for i in range(3):
                u = (i + 1) / 4
                mid = a + u * (b - a)
                point.append((mid[0] + 2.2 * np.cos(4 * u), mid[1] + 2.2 * np.sin(4 * u), up * (7 + 1.5 * u)))
    return np.array(point[:LENGTH])


def distances(x):
    return np.linalg.norm(x[:, None] - x[None], axis=-1)


def alignment(contacts, signs, rng):
    """Gibbs sampling: every sequence is drawn on its own from the coupling model."""
    J = np.zeros((LENGTH, LENGTH))
    J[contacts[:, 0], contacts[:, 1]] = COUPLING * signs
    J = J + J.T
    field = rng.normal(0, 0.2, LENGTH)
    s = rng.choice([-1.0, 1.0], (SEQUENCES, LENGTH))
    for _ in range(SWEEPS):
        for i in range(LENGTH):
            p = 1 / (1 + np.exp(-2 * (field[i] + s @ J[i])))
            s[:, i] = np.where(rng.random(SEQUENCES) < p, 1, -1)
    return s


def signal(s):
    """How strongly each pair of positions varies together, through others or directly."""
    C = np.cov(s.T) + 0.05 * np.eye(LENGTH)
    return np.abs(np.linalg.inv(C) if DIRECT else C)


def ranked_pairs(score):
    far = np.triu(np.ones((LENGTH, LENGTH)), SEP) > 0
    i, j = np.nonzero(far)
    order = np.argsort(-score[i, j])
    return np.c_[i[order], j[order]]


def fold(predicted, rng):
    """Roll downhill from several random coils; keep the shape that breaks the fewest restraints."""
    want = np.zeros((LENGTH, LENGTH), bool)
    want[predicted[:, 0], predicted[:, 1]] = want[predicted[:, 1], predicted[:, 0]] = True
    far = np.abs(np.arange(LENGTH)[:, None] - np.arange(LENGTH)) >= SEP
    apart = far & ~want
    chain = np.eye(LENGTH, k=1) + np.eye(LENGTH, k=-1) > 0
    other = ~np.eye(LENGTH, dtype=bool)

    def terms(d):
        """Each entry: (weight, how far the pair is from where it should be)."""
        return [(3.0, chain * (d - BOND)),                              # hold the chain together
                (1.0, np.where(want & (d > CUT), d - CUT, 0)),           # a predicted contact: within 8 A
                (0.4, np.where(apart & (d < CUT), d - CUT, 0)),          # no contact predicted: beyond 8 A
                (2.0, np.where(other & (d < PUSH), d - PUSH, 0))]        # nothing overlaps

    best, best_energy = None, np.inf
    for _ in range(RESTARTS):
        x = np.c_[2 * np.arange(LENGTH) + rng.normal(0, 1, LENGTH), rng.normal(0, 2, (LENGTH, 2))]
        speed = np.zeros_like(x)
        for it in range(500):
            delta = x[:, None] - x[None]
            d = np.maximum(np.linalg.norm(delta, axis=-1), 0.2)
            force = sum(w * off for w, off in terms(d))
            gradient = (2 * (force / d)[..., None] * delta).sum(1)
            speed = 0.85 * speed - 0.015 * (1 - 0.8 * it / 500) * gradient
            x = x + speed
        d = np.maximum(distances(x), 0.2)
        energy = sum(w * (off**2).sum() for w, off in terms(d)) / 2
        if energy < best_energy:
            best, best_energy = x, energy
    return best, best_energy


def rmsd(a, b):
    """Best fit of b onto a, allowing a mirror image: contacts cannot tell the two apart."""
    a, b = a - a.mean(0), b - b.mean(0)
    U, _, Vt = np.linalg.svd(b.T @ a)
    return np.sqrt(((b @ (U @ Vt) - a)**2).sum(1).mean())


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
true_x = bundle()
pairs = np.argwhere(np.triu(distances(true_x) < CUT, SEP))
is_contact = np.zeros((LENGTH, LENGTH), bool)
is_contact[pairs[:, 0], pairs[:, 1]] = is_contact[pairs[:, 1], pairs[:, 0]] = True
score = signal(alignment(pairs, np.random.default_rng(11).choice([-1, 1], len(pairs)), rng))
order = ranked_pairs(score)
top = order[:LENGTH]
predicted = order[:round(TAKE * LENGTH)]
folded, energy = fold(predicted, rng)
error = rmsd(true_x, folded)
depths, curve = [32, 63, 125, 250, 500, 1000], {True: [], False: []}
for DIRECT in (False, True):
    for SEQUENCES in depths:
        s = alignment(pairs, np.random.default_rng(11).choice([-1, 1], len(pairs)), np.random.default_rng([SEED, SEQUENCES]))
        hit = ranked_pairs(signal(s))[:LENGTH]
        curve[DIRECT].append(is_contact[hit[:, 0], hit[:, 1]].mean())

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["map", "true", "folded"], ["map", "curve", "curve"]], figsize=(11.5, 6),
                             width_ratios=[1.3, 1, 1], layout="constrained")
picture = np.triu(score / score[np.triu(np.ones((LENGTH, LENGTH)), SEP) > 0].max(), 1)
ax["map"].imshow(picture, cmap="Purples", vmin=0, vmax=1)
ax["map"].plot(pairs[:, 0], pairs[:, 1], "s", color="0.75", ms=4.5)
right = is_contact[predicted[:, 0], predicted[:, 1]]
ax["map"].plot(predicted[right, 0], predicted[right, 1], "s", color="C0", ms=4.5, label="predicted, right")
ax["map"].plot(predicted[~right, 0], predicted[~right, 1], "s", color="C1", ms=4.5, label="predicted, wrong")
ax["map"].plot([], [], "s", color="0.75", label="true contact")
ax["map"].set(title="signal above, contacts below", xlabel="position", ylabel="position")
ax["map"].legend(fontsize=8, loc="upper left")
ax["map"].grid(False)
for key, x, title in [("true", true_x, "true shape"), ("folded", folded, f"folded from contacts: {error:.1f} Å")]:
    x = x - x.mean(0)
    if key == "folded":
        U, _, Vt = np.linalg.svd(x.T @ (true_x - true_x.mean(0)))
        x = x @ (U @ Vt)
    for part, colour in [(slice(0, 10), "C0"), (slice(10, 23), "C2"), (slice(23, LENGTH), "C4")]:
        ax[key].plot(x[part, 0], x[part, 1], "o-", color=colour, ms=4)
    ax[key].set(title=title, xticks=[], yticks=[], aspect="equal")
for direct, colour, label in [(True, "C0", "the direct part"), (False, "C3", "positions that vary together")]:
    ax["curve"].semilogx(depths, curve[direct], "o-", color=colour, label=label)
ax["curve"].set(title=f"of the top {LENGTH} pairs, true contacts", xlabel="sequences in the alignment", ylim=(0, 1.05))
ax["curve"].legend(fontsize=8)

print(f"true contacts: {len(pairs)}")
print(f"of the top {LENGTH} pairs, true contacts: {is_contact[top[:, 0], top[:, 1]].mean():.0%}")
print(f"of the {len(predicted)} used for folding: {right.mean():.0%} true")
print(f"folded shape: {error:.1f} Å from the truth, restraints still broken: {energy:.0f}")
print("depth:", depths)
print("direct part :", [f"{v:.2f}" for v in curve[True]])
print("correlation :", [f"{v:.2f}" for v in curve[False]])
plt.show()
