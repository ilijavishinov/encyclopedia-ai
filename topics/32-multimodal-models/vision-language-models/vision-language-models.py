"""Vision-language models: giving an LLM eyes.

A "language model" with fixed word vectors answers questions about pictures it
was never made for. Only a small projector is trained: it turns image features
into vectors that the language model can read.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MERGE = 1             # 1, 2, 3 or 6: join MERGE x MERGE patches into one image token
TRAINING_PAIRS = 2000  # (picture, question, answer) examples
ENCODER_NOISE = 0.05
STEPS = 400
SEED = 0

COLOURS = ["red", "blue", "green", "yellow"]
SHAPES = ["circle", "square", "triangle", "star"]
WORDS = COLOURS + SHAPES
PAINT, MARK = ["C7", "C0", "C2", "C3"], ["o", "s", "^", "*"]
GRID, D_VISION, D_WORD = 6, 16, 20
LOOK, SPEAK = 6.0, 6.0    # fixed sharpness of the LLM's attention and of its answer
rng = np.random.default_rng(SEED)


def unit_rows(n, d):
    v = rng.normal(size=(n, d))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# Two frozen parts that know nothing about each other.
word_vectors = unit_rows(8, D_WORD)         # the language model's vectors of the 8 words
encoder_directions = unit_rows(8, D_VISION)  # how the vision encoder writes down the same 8 properties


def make_scenes(n):
    """Three objects per picture: different patches, different colours, different shapes."""
    patch = np.argsort(rng.random((n, GRID**2)), axis=1)[:, :3]
    colour = np.argsort(rng.random((n, 4)), axis=1)[:, :3]
    shape = np.argsort(rng.random((n, 4)), axis=1)[:, :3]
    x = ENCODER_NOISE * rng.normal(size=(n, GRID**2, D_VISION))
    for k in range(3):
        x[np.arange(n), patch[:, k]] += encoder_directions[colour[:, k]] + encoder_directions[4 + shape[:, k]]
    k = GRID // MERGE                       # add up the features inside each MERGE x MERGE block
    tokens = x.reshape(n, k, MERGE, k, MERGE, D_VISION).sum((2, 4)).reshape(n, k * k, D_VISION)
    return patch, colour, shape, tokens


def make_questions(colour, shape):
    """Ask about one object: half of the time for its colour, half of the time for its shape."""
    n = np.arange(len(colour))
    which, ask_shape = rng.integers(3, size=len(n)), rng.integers(2, size=len(n))
    c, s = colour[n, which], shape[n, which]
    query = np.where(ask_shape[:, None], word_vectors[c], word_vectors[4 + s])
    options = np.where(ask_shape[:, None, None], word_vectors[4:], word_vectors[:4])
    return query, options, np.where(ask_shape, s, c)


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def language_model(tokens, query, options):
    """Frozen: one attention step over the image tokens, then compare with the possible answers."""
    attention = softmax(LOOK * np.einsum("btd,bd->bt", tokens, query))
    seen = np.einsum("bt,btd->bd", attention, tokens)
    return attention, seen, softmax(SPEAK * np.einsum("bad,bd->ba", options, seen))


def gradient(W, x, query, options, answer):
    """d loss / d W, passed back through the frozen language model."""
    tokens = x @ W
    attention, seen, p = language_model(tokens, query, options)
    p[np.arange(len(p)), answer] -= 1
    g_seen = SPEAK * np.einsum("ba,bad->bd", p, options)
    g_attention = LOOK * attention * (np.einsum("btd,bd->bt", tokens, g_seen) - (seen * g_seen).sum(1, keepdims=True))
    g_tokens = attention[..., None] * g_seen[:, None] + g_attention[..., None] * query[:, None]
    return np.einsum("btk,btd->kd", x, g_tokens) / len(x)


def accuracy(W, x, question):
    return np.mean(language_model(x @ W, *question[:2])[2].argmax(1) == question[2])


# --- train the projector with Adam ---------------------------------------
_, colour, shape, x = make_scenes(TRAINING_PAIRS)
question = make_questions(colour, shape)
test_patch, test_colour, test_shape, test_x = make_scenes(1000)
test_question = make_questions(test_colour, test_shape)
W = 0.02 * rng.normal(size=(D_VISION, D_WORD))
m, v, history = np.zeros_like(W), np.zeros_like(W), [(0, accuracy(W, test_x, test_question))]
for step in range(1, STEPS + 1):
    batch = rng.integers(TRAINING_PAIRS, size=32)
    g = gradient(W, x[batch], *(q[batch] for q in question))
    m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g**2
    rate = 0.02 * (1 - 0.9 * step / STEPS)
    W -= rate * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.99**step)) + 1e-8)
    if step % 20 == 0:
        history.append((step, accuracy(W, test_x, test_question)))

# --- draw: first test picture, "what colour is the <first shape>?" --------
query = word_vectors[4 + test_shape[0, 0]][None]
tokens = test_x[:1] @ W
attention, _, p = language_model(tokens, query, word_vectors[None, :4])
k = GRID // MERGE
fig, ax = plt.subplots(2, 2, figsize=(9, 8), layout="constrained")
image, labels, answer, curve = ax.ravel()
for a in (image, labels):
    a.set(xlim=(0, GRID), ylim=(GRID, 0), aspect="equal", xticks=range(0, GRID + 1, MERGE), yticks=range(0, GRID + 1, MERGE))
    a.tick_params(labelbottom=False, labelleft=False, length=0)
for patch, c, s in zip(test_patch[0], test_colour[0], test_shape[0]):
    image.scatter(patch % GRID + 0.5, patch // GRID + 0.5, s=420, marker=MARK[s], color=PAINT[c])
image.set_title("the picture, cut into patches")
labels.imshow(attention.reshape(k, k), extent=(0, GRID, GRID, 0), vmin=0, vmax=1.6)
similarity = tokens[0] @ word_vectors.T
for t, row in enumerate(similarity):
    close = [WORDS[i] for i in np.argsort(-row) if row[i] > 0.6]
    labels.text((t % k + 0.5) * MERGE, (t // k + 0.5) * MERGE, "\n".join(close), ha="center", va="center", fontsize=8)
labels.set_title("image tokens and the words they resemble")
answer.bar(COLOURS, p[0], color=PAINT)
answer.set(title=f"What colour is the {SHAPES[test_shape[0, 0]]}?", ylabel="probability", ylim=(0, 1.05))
curve.plot(*np.array(history).T, label="1000 new pictures")
curve.axhline(1 / 3, color="0.6", ls="--", label="guess among the 3 objects")
curve.set(title="training the projector", xlabel="training step", ylabel="test accuracy", ylim=(0, 1.05))
curve.legend(loc="lower right")

print(f"image tokens         {k * k}")
print(f"trained weights      {W.size} (projector only)")
print(f"accuracy, untrained  {history[0][1]:.1%}")
print(f"accuracy, trained    {history[-1][1]:.1%}")
print(f"example              colour of the {SHAPES[test_shape[0, 0]]}: {COLOURS[p[0].argmax()]} ({p[0].max():.0%}),",
      f"truth {COLOURS[test_colour[0, 0]]}")
plt.show()
