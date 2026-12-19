"""Image captioning & visual question answering.

Trains one small attention model to caption pictures and to answer questions
about colours, then compares it with a "model" that never looks at the picture.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
USUAL_SHARE = 0.90  # how often an object has its usual colour in the training pictures (0.25 = never special)
BLUR = 0.6          # noise on the colours the model sees
SEED = 0
STEPS, BATCH, N_TRAIN, N_TEST = 300, 24, 1500, 2000

VOCABULARY = ["a", "above", "banana", "apple", "leaf", "yellow", "red", "green", "blue"]
THINGS = ["banana", "apple", "leaf"]                 # usually yellow, red, green
PAINT, MARK = ["C3", "C7", "C2", "C0"], ["$banana$", "$apple$", "$leaf$"]
GRID = 6
rng = np.random.default_rng(SEED)


def make_scenes(n, random_colours=False):
    """Two different things, the first one higher up than the second."""
    kind = np.argsort(rng.random((n, 3)), axis=1)[:, :2]
    row = np.sort(np.argsort(rng.random((n, GRID)), axis=1)[:, :2], axis=1)
    column = rng.integers(GRID, size=(n, 2))
    other = (kind + rng.integers(1, 4, size=(n, 2))) % 4
    colour = np.where(rng.random((n, 2)) < USUAL_SHARE, kind, other)
    if random_colours:
        colour = rng.integers(4, size=(n, 2))
    # features per patch: something there?, height, 4 blurred colour channels, 3 shape channels, constant
    x = np.zeros((n, GRID**2, 10))
    x[..., 2:6] = BLUR * rng.normal(size=(n, GRID**2, 4))
    x[..., 6:9] = 0.1 * rng.normal(size=(n, GRID**2, 3))
    x[..., 9] = 1
    i = np.arange(n)
    for k in range(2):
        p = row[:, k] * GRID + column[:, k]
        x[i, p, 0] = 1
        x[i, p, 1] = (2.5 - row[:, k]) / 2.5
        x[i, p, 2 + colour[:, k]] += 1
        x[i, p, 6 + kind[:, k]] += 1
    return {"kind": kind, "colour": colour, "place": row * GRID + column, "x": x}


def tasks(s):
    """(prompt, right word): prompts 0-6 are the caption positions, 7-9 ask for the colour of a thing."""
    colour, kind, n = 5 + s["colour"], 2 + s["kind"], len(s["x"])
    words = np.c_[np.zeros(n, int), colour[:, 0], kind[:, 0], np.ones(n, int), np.zeros(n, int), colour[:, 1], kind[:, 1], colour]
    prompt = np.c_[np.tile(np.arange(7), (n, 1)), 7 + s["kind"]]
    return prompt, words


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def look_and_say(x, prompt):
    """Attention with the query of each prompt, then a probability for every word."""
    attention = softmax(np.einsum("bpf,btf->btp", x, query[prompt]))
    seen = np.einsum("btp,bpf->btf", attention, x)
    return attention, seen, softmax(np.einsum("btwf,btf->btw", output[prompt], seen))


# --- train with Adam ------------------------------------------------------
query = 0.1 * rng.normal(size=(10, 10))         # one query per prompt
output = 0.1 * rng.normal(size=(10, len(VOCABULARY), 10))
train = make_scenes(N_TRAIN)
prompts, words = tasks(train)
params, m, v = [query, output], [0 * query, 0 * output], [0 * query, 0 * output]
for step in range(1, STEPS + 1):
    b = rng.integers(N_TRAIN, size=BATCH)
    x, prompt = train["x"][b], prompts[b]
    attention, seen, p = look_and_say(x, prompt)
    np.put_along_axis(p, words[b][..., None], np.take_along_axis(p, words[b][..., None], -1) - 1, -1)  # d loss / d score
    g_seen = np.einsum("btw,btwf->btf", p, output[prompt])
    g_score = attention * (np.einsum("btf,bpf->btp", g_seen, x) - (g_seen * seen).sum(-1, keepdims=True))
    grads = [np.zeros_like(query), np.zeros_like(output)]
    np.add.at(grads[0], prompt, np.einsum("btp,bpf->btf", g_score, x) / BATCH)
    np.add.at(grads[1], prompt, np.einsum("btw,btf->btwf", p, seen) / BATCH)
    rate = 0.1 * (1 - 0.8 * step / STEPS)
    for w, g, mi, vi in zip(params, grads, m, v):
        mi += 0.1 * (g - mi)
        vi += 0.01 * (g**2 - vi)
        w -= rate * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.99**step)) + 1e-8)

# --- test: colour questions ------------------------------------------------
score = {}
for name in ["usual colours", "random colours"]:
    test = make_scenes(N_TEST, random_colours=name == "random colours")
    answers = look_and_say(test["x"], 7 + test["kind"])[2].argmax(-1) - 5
    wrong = answers != test["colour"]
    score[name] = [np.mean(~wrong), np.mean(test["kind"] == test["colour"])]   # looking, eyes closed
habit = np.mean((answers == test["kind"])[wrong]) if wrong.any() else 0

# show a picture where habit wins in the caption and in the answer (if there is one)
prompt = np.c_[np.tile(np.arange(7), (400, 1)), 7 + test["kind"][:400]]
everything = look_and_say(test["x"][:400], prompt)[2].argmax(-1)
habit_word = 5 + test["kind"][:400, 1]
fooled = wrong[:400, 1] & ~wrong[:400, 0] & (everything[:, 5] == habit_word) & (everything[:, 8] == habit_word)
i = np.argmax(fooled)
attention, _, p = look_and_say(test["x"][i:i + 1], prompt[i:i + 1])
caption = [VOCABULARY[w] for w in p[0].argmax(-1)]

# --- draw -------------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["picture", "words"], ["score", "score"]], figsize=(9, 7.5),
                             height_ratios=[1.5, 1], layout="constrained")
a = ax["picture"]
a.imshow(np.sqrt(attention[0, 5]).reshape(GRID, GRID), cmap="Greys_r", vmin=-1.5, vmax=1, extent=(0, GRID, GRID, 0))
for k, c, place in zip(test["kind"][i], test["colour"][i], test["place"][i]):
    a.scatter(place % GRID + 0.5, place // GRID + 0.5, s=1100, marker=MARK[k], color=PAINT[c])
a.set(title=f'"{" ".join(caption[:7])}"', xticks=[], yticks=[], xlabel="bright patch = where it looks for the second colour")
a.grid(False)
y = np.arange(len(VOCABULARY))
habit_bars = np.zeros(len(VOCABULARY))
habit_bars[5:] = (1 - USUAL_SHARE) / 3
habit_bars[5 + test["kind"][i, 1]] = USUAL_SHARE
ax["words"].barh(y - 0.2, p[0, 8], 0.38, label="looking at the picture")
ax["words"].barh(y + 0.2, habit_bars, 0.38, label="eyes closed")
ax["words"].set(title=f"What colour is the {THINGS[test['kind'][i, 1]]}? (it is {VOCABULARY[5 + test['colour'][i, 1]]})",
                xlabel="probability", yticks=y, yticklabels=VOCABULARY, xlim=(0, 1))
ax["words"].invert_yaxis()
ax["words"].legend(loc="upper right")
for j, label in enumerate(["model that looks at the picture", "only the question, usual colour"]):
    bars = ax["score"].bar(np.arange(2) + (j - 0.5) * 0.36, [score[s][j] for s in score], 0.34, label=label)
    ax["score"].bar_label(bars, fmt=lambda v: f"{v:.0%}")
ax["score"].set(ylabel="right answers", xticks=[0, 1], xticklabels=[f"test pictures with {s}" for s in score], ylim=(0, 1.3))
ax["score"].legend(loc="upper right", ncols=2)

for s, (see, blind) in score.items():
    print(f"{s:<16} looking {see:.1%}, eyes closed {blind:.1%}")
print(f"mistakes on random colours that name the usual colour: {habit:.0%}")
print(f'example caption  "{" ".join(caption[:7])}"')
plt.show()
