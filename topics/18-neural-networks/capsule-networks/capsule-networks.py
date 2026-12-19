"""Capsule networks: routing by agreement.

Two parts (a rectangle and a triangle) each vote for the pose of two possible
wholes (a house and a boat). Dynamic routing sends every part to the whole
whose other votes agree with it. The part-to-whole relations are fixed by hand.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ARRANGEMENT = "house"   # house, boat, upside-down house, scattered parts
SCENE_ANGLE = 0         # rotate the whole scene, in degrees
ITERATIONS = 3          # routing rounds, 1 to 5
TOLERANCE = 0.15        # how far two votes may differ and still "agree"
FEATURES = 200          # length of the vector that encodes a pose
SEED = 17               # only for the random features

# outlines of the parts, and where each part sits inside each whole: x, y, angle
SHAPES = {"rectangle": np.array([[-0.4, -0.25], [0.4, -0.25], [0.4, 0.25], [-0.4, 0.25]]),
          "triangle": np.array([[-0.5, -0.2], [0.5, -0.2], [0, 0.3]])}
PARTS, WHOLES = list(SHAPES), ["house", "boat"]
RELATION = np.array([[[0, -0.25, 0], [0, -0.25, 0]],              # rectangle in house, in boat: the same
                     [[0, 0.20, 0], [0, 0.50, -np.pi / 2]]])      # triangle: upright roof, or sideways sail
SCENES = {"house": RELATION[:, 0], "boat": RELATION[:, 1],
          "upside-down house": np.array([[0, 0.25, 0], [0, -0.3, np.pi]]),
          "scattered parts": np.array([[-0.9, 0.35, 0.5], [0.8, -0.5, 2.2]])}


def rotate(points, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray(points) @ np.array([[c, s], [-s, c]])


def place(frame, relation):
    """Pose of a part, given the pose of the whole (frame) and the part's place inside it."""
    return np.r_[frame[:2] + rotate(relation[:2], frame[2]), frame[2] + relation[2]]


def vote(part, relation):
    """The inverse: where must the whole be, if this part sits inside it in the usual place?"""
    angle = part[2] - relation[2]
    return np.r_[part[:2] - rotate(relation[:2], angle), angle]


def encode(pose):
    """Pose -> unit vector. Two such vectors have dot product near 1 if the poses agree, near 0 if not."""
    z = np.array([pose[0], pose[1], 0.6 * np.cos(pose[2]), 0.6 * np.sin(pose[2])])
    f = np.cos(frequencies @ z / TOLERANCE + phases)              # random Fourier features
    return f / np.linalg.norm(f)


def squash(s):
    """Keep the direction, map the length into [0, 1)."""
    n2 = (s**2).sum(-1, keepdims=True)
    return n2 / (1 + n2) * s / np.sqrt(n2)


def route(U, rounds):
    """Dynamic routing. U[i, j] = vote vector of part i for whole j."""
    b, trace = np.zeros(U.shape[:2]), []
    for _ in range(rounds):
        c = np.exp(b) / np.exp(b).sum(1, keepdims=True)           # every part splits itself over the wholes
        v = squash(np.einsum("ij,ijk->jk", c, U))                 # every whole adds up the votes it receives
        b = b + np.einsum("ijk,jk->ij", U, v)                     # agreement raises the coupling
        trace.append((c, np.linalg.norm(v, axis=1)))
    return trace


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
frequencies, phases = rng.normal(size=(FEATURES, 4)), rng.uniform(0, 2 * np.pi, FEATURES)
turn = np.radians(SCENE_ANGLE)
parts = np.array([place(np.array([0, 0, turn]), p) for p in SCENES[ARRANGEMENT]])
votes = np.array([[vote(p, RELATION[i, j]) for j in range(2)] for i, p in enumerate(parts)])
trace = route(np.array([[encode(v) for v in row] for row in votes]), 5)
coupling, length = trace[ITERATIONS - 1]

# pose of each whole: average of the votes, weighted by coupling (angles are averaged on the circle)
w = coupling / coupling.sum(0)
pose = np.c_[np.einsum("ij,ijd->jd", w, votes[..., :2]),
             np.arctan2((w * np.sin(votes[..., 2])).sum(0), (w * np.cos(votes[..., 2])).sum(0))]


# --- draw ---------------------------------------------------------------
def outline(ax, part, at, **style):
    ax.add_patch(plt.Polygon(at[:2] + rotate(SHAPES[part], at[2]), **style))


fig, (scene, ax) = plt.subplots(2, 1, figsize=(8, 8.5), height_ratios=[1.9, 1], layout="constrained")
for i, part in enumerate(PARTS):
    outline(scene, part, parts[i], fc="0.6", ec="k", alpha=0.5, label="the two parts" if i == 0 else None)
    scene.text(*parts[i, :2], part, ha="center", va="center", fontsize=9)
for j, whole in enumerate(WHOLES):
    for i, voter in enumerate(PARTS):                             # one dashed house (or boat) per vote
        for k, part in enumerate(PARTS):
            outline(scene, part, place(votes[i, j], RELATION[k, j]), fill=False, ec=f"C{j}", ls="--", lw=1.3,
                    alpha=0.15 + 0.85 * coupling[i, j], label=f"votes for {whole}" if i == k == 0 else None)
    if length[j] > 0.5:
        for k, part in enumerate(PARTS):
            outline(scene, part, place(pose[j], RELATION[k, j]), fill=False, ec=f"C{j}", lw=2 + 4 * length[j],
                    alpha=0.8, label=f"active whole: {whole}" if k == 0 else None)
scene.set(aspect="equal", xlim=(-1.6, 1.6), ylim=(-1.15, 1.15), xticks=[], yticks=[],
          title=f"{ARRANGEMENT}: votes after {ITERATIONS} routing rounds (faded = low coupling)")
scene.legend(loc="lower left")

rounds = np.arange(1, 6)
for j, whole in enumerate(WHOLES):
    ax.plot(rounds, [t[1][j] for t in trace], "o-", lw=2, label=f"{whole} capsule")
ax.axhline(0.8, color="0.6", ls="--", label="maximum for two agreeing parts")
ax.axvline(ITERATIONS, color="0.6", ls=":")
ax.set(xlabel="routing iteration", ylabel="capsule length", xticks=rounds, ylim=(0, 1))
ax.legend(ncols=3, loc="upper left")

print(f"arrangement: {ARRANGEMENT}, {ITERATIONS} routing rounds")
print(f"{'capsule length':<24}" + "   ".join(f"{n} {v:.2f}" for n, v in zip(WHOLES, length)))
for i, part in enumerate(PARTS):
    print(f"{part + ' coupling':<24}" + "   ".join(f"{n} {c:.0%}" for n, c in zip(WHOLES, coupling[i])))
votes_agree = np.exp(-0.5 * (np.linalg.norm(votes[0, :, :2] - votes[1, :, :2], axis=1)**2
                             + 0.72 * (1 - np.cos(votes[0, :, 2] - votes[1, :, 2]))) / TOLERANCE**2)
print(f"{'agreement of the votes':<24}" + "   ".join(f"{n} {a:.2f}" for n, a in zip(WHOLES, votes_agree)))
plt.show()
