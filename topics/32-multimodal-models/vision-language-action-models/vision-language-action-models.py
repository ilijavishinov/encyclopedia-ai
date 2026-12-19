"""Vision-language-action models: from a sentence to a movement.

A simulated robot hand passes an obstacle. Compares three ways to produce movements from the
same demonstrations: the average, tokens and flow matching, for short and long chunks.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
INSTRUCTION = "pick up the dinosaur"   # or any other sentence in SENTENCES
WEB_DATA = True         # also trained on web data?
HEAD = "average"        # average, tokens, tokens-4 or flow
CHUNK = 16              # movements per look: 1, 2, 4, 8, 16 or 32
THINKING = 2            # time per look, in movements
DISTURBANCE = 0.01      # random push per movement (1 = width of the table)
SEED = 5

RUNS, STEPS, TIME, DEMOS, WIDTH, MAX_MOVE = 100, 40, 90, 45, 0.035, 0.05
OBSTACLE, RADIUS = np.array([0.5, 0.48]), 0.12
NAMES, OBJECTS = ["apple", "dinosaur", "can"], np.array([[0.14, 0.86], [0.5, 0.9], [0.86, 0.86]])
# hand-made word properties: fruit, animal, drink, healthy, very old
WORDS = np.array([[1, 0, 0, 0.8, 0], [0, 1, 0, 0, 1], [0, 0, 1, 0, 0]])
SENTENCES = {"pick up the apple": (WORDS[0], 0, True), "pick up the dinosaur": (WORDS[1], 1, True),
             "pick up the can": (WORDS[2], 2, True), "pick up the extinct animal": ([0, 0.9, 0, 0, 1], 1, False),
             "I am thirsty": ([0.2, 0, 1, 0.1, 0], 2, False), "bring me a healthy snack": ([0.8, 0, 0, 1, 0], 0, False)}
HEADS, CHUNKS, BINS = ["average", "tokens", "tokens-4", "flow"], [1, 2, 4, 8, 16, 32], {"tokens": 256, "tokens-4": 4}


def demonstration(goal, index, rng):
    """The expert picks a side, steers around the obstacle and then to the object."""
    x0 = 0.5 + 0.06 * rng.standard_normal()
    side = 1 if rng.random() < 1 / (1 + np.exp(-10 * (x0 - 0.5) - 6 * (index - 1))) else -1
    way = OBSTACLE + [side * (RADIUS + 0.09 + 0.03 * rng.random()), 0.02 * rng.standard_normal()]
    path, speed, passed = [np.array([x0, 0.06])], np.array([0, 0.02]), False
    for _ in range(STEPS):
        p = path[-1]
        passed |= p[1] > OBSTACLE[1] - 0.01
        shortcut = abs(goal[0] - 0.5) > 0.2 and np.sign(goal[0] - 0.5) == side and abs(p[0] - 0.5) > 0.2
        to = (goal if passed or shortcut else way) - p
        distance = np.linalg.norm(to) + 1e-9
        speed = 0.5 * speed + 0.5 * to / distance * min(0.034, distance)
        p = p + speed + 0.004 * rng.standard_normal(2)
        path.append(goal if np.linalg.norm(goal - p) < 0.012 else p)
    return np.array(path)


def predict(place, demos, head, chunk, rng):
    """The next movements. Looks up what people did near this place (in a real model: the network)."""
    distance = ((demos[:, :-1] - place) ** 2).sum(-1) / (2 * WIDTH**2)
    who, when = np.nonzero(distance < distance.min() + 4.5)
    weight = np.exp(distance.min() - distance[who, when])
    weight /= weight.sum()
    times = np.minimum(when[:, None] + np.arange(chunk + 1), STEPS)
    moves = np.diff(demos[who[:, None], times], axis=1)                        # (candidate, movement, x/y)
    if head == "average":
        return np.tensordot(weight, moves, 1)
    if head in BINS:                                                           # draw one, rounded to the token grid
        one = moves[rng.choice(len(moves), p=weight)]
        token = np.floor(np.clip((one + MAX_MOVE) / (2 * MAX_MOVE), 0, 0.9999) * BINS[head])
        return (token + 0.5) / BINS[head] * 2 * MAX_MOVE - MAX_MOVE
    scale, a = 0.02, rng.standard_normal((chunk, 2))                           # flow matching: start with noise ...
    for s in np.arange(10) / 10:                                               # ... and follow the exact flow field
        logit = np.log(weight) - ((a - s * moves / scale) ** 2).sum((1, 2)) / (2 * (1 - s) ** 2)
        w = np.exp(logit - logit.max())
        a = a + 0.1 * (np.tensordot(w / w.sum(), moves / scale, 1) - a) / (1 - s)
    return a * scale


def run(demos, goal, head, chunk, rng):
    """Look (costs time), carry out a chunk blindly, look again."""
    p, clock = np.array([0.5 + 0.06 * rng.standard_normal(), 0.06]), 0
    path = [p]
    while True:
        clock += THINKING
        for move in predict(p, demos, head, chunk, rng):
            clock += 1
            if clock > TIME:
                return "late", path
            p = p + move + DISTURBANCE * rng.standard_normal(2)
            path.append(p)
            if np.hypot(*(p - OBSTACLE)) < RADIUS:
                return "crash", path
            if np.hypot(*(p - goal)) < 0.05:
                return "done", path


# --- compute --------------------------------------------------------------
rng = np.random.default_rng(SEED)
demos = [np.array([demonstration(goal, i, rng) for _ in range(DEMOS)]) for i, goal in enumerate(OBJECTS)]
meaning, wanted, demonstrated = SENTENCES[INSTRUCTION]
fit = WORDS @ meaning / np.linalg.norm(WORDS, axis=1) / np.linalg.norm(meaning) * (demonstrated or WEB_DATA)
belief = np.exp(6 * fit) / np.exp(6 * fit).sum()                              # which object is meant?

outcome, examples = {}, []
for head in HEADS:
    for chunk in CHUNKS:
        results = []
        for _ in range(RUNS):
            target = rng.choice(3, p=belief)
            result, path = run(demos[target], OBJECTS[target], head, chunk, rng)
            results.append("wrong" if result == "done" and target != wanted else result)
            if (head, chunk) == (HEAD, CHUNK) and len(examples) < 14:
                examples.append((results[-1], np.array(path)))
        outcome[head, chunk] = {k: results.count(k) / RUNS for k in ("done", "crash", "late", "wrong")}

# --- draw -------------------------------------------------------------------
fig, (left, middle, right) = plt.subplots(1, 3, figsize=(13, 4.8), layout="constrained")
colors = {"done": "C2", "crash": "C7", "late": "C3", "wrong": "C6"}
ring, best = np.array([0.5, 0.24]), belief.argmax()
for result, path in examples:
    left.plot(*path.T, color=colors[result], alpha=0.8)
    left.plot(*path[-1], "o", color=colors[result], ms=4)
for name, colour in colors.items():
    left.plot([], [], color=colour, label=name)
for name, place, share in zip(NAMES, OBJECTS, belief):
    left.plot(*place, "o", mfc="none", mec="k", ms=12)
    left.annotate(f"{name} {share:.0%}", place, (0, 9), textcoords="offset points", ha="center")
left.set(title=f'"{INSTRUCTION}", {HEAD}, {CHUNK} per chunk', xlim=(0, 1), ylim=(0, 1))
left.legend(loc="lower left")
for path in demos[best]:
    middle.plot(*path.T, color="0.75", lw=0.8)
for _ in range(25):
    chunk = ring + np.cumsum(predict(ring, demos[best], HEAD, CHUNK, rng), axis=0)
    middle.plot(*np.vstack([ring, chunk]).T, color="C0", alpha=0.7)
middle.plot(*ring, "o", mfc="none", mec="C1", ms=12, mew=2)
middle.set(title="demonstrations (grey), 25 predictions (blue)", xlim=(0, 1), ylim=(0, 1))
for ax in (left, middle):
    ax.add_patch(plt.Circle(OBSTACLE, RADIUS, color="0.4"))
    ax.set(aspect="equal", xticks=[], yticks=[])
for head, colour in zip(HEADS, ("C1", "C6", "C4", "C0")):
    right.plot([outcome[head, c]["done"] for c in CHUNKS], "o-", color=colour, lw=3 if head == HEAD else 1.5, label=head)
right.set(title=f"success in {RUNS} runs", xlabel="movements per chunk", ylim=(0, 1.02), xticks=range(6), xticklabels=CHUNKS)
right.yaxis.set_major_formatter("{x:.0%}")
right.legend()

print("success         " + "".join(f"{c:>6}" for c in CHUNKS) + "  movements per chunk")
for head in HEADS:
    print(f"{head:<16}" + "".join(f"{outcome[head, c]['done']:>6.0%}" for c in CHUNKS))
print(f"{HEAD}, {CHUNK} per chunk: " + ", ".join(f"{k} {v:.0%}" for k, v in outcome[HEAD, CHUNK].items()))
plt.show()
