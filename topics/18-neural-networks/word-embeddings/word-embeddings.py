"""Word embeddings: word2vec (skip-gram with negative sampling) on a tiny corpus.

Every word gets a vector. Words that really occur together are pushed toward a
high dot product, random pairs toward a low one, and words used alike end up close.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
WINDOW = 2             # context words on each side (1 to 4)
NEGATIVES = 5          # random "wrong" words per real pair
LEARNING_RATE = 0.05
STEPS = 100_000        # one step = one (word, context) pair; the page starts at 20,000
QUERY = "king"
ANALOGY = "king man woman"   # a b c means a - b + c
DIM = 16
SEED = 0

CORPUS = """the king rules the kingdom from the castle | the queen rules the kingdom from the castle
the prince lives in the castle with the king | the princess lives in the castle with the queen
a man is a person and a woman is a person | the king is a man and the queen is a woman
the prince is a boy and the princess is a girl | the boy will grow into a man
the girl will grow into a woman | the man and the woman walk in the city
the boy and the girl play in the park | the dog chases the cat in the park
the cat chases the mouse in the house | a dog is an animal and a cat is an animal
the horse runs in the field | the cow eats grass in the field | the mouse eats cheese in the house
the dog eats meat | the man eats bread and cheese | the woman eats bread and apple | the girl eats an apple
the boy eats bread | apple and banana are fruit | bread and cheese are food | meat and rice are food
banana is a sweet fruit | rice is food from the field | paris is a city in france | rome is a city in italy
berlin is a city in germany | france and italy and germany are countries | the king of france lives in paris
the queen of italy lives in rome | people walk in the city of berlin"""
STOP_WORDS = set("the a an and is are in of from with will into".split())
GROUPS = {             # only used to colour the plot
    "royal": ("C6", "king queen prince princess castle kingdom rules"),
    "person": ("C0", "man woman boy girl person people"),
    "animal": ("C2", "dog cat mouse horse cow animal"),
    "food": ("C1", "apple banana bread cheese meat rice fruit food grass sweet"),
    "place": ("C4", "paris rome berlin france italy germany city countries"),
}


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def train(pairs, word_frequency, rng):
    V = rng.normal(0, 0.1, (len(words), DIM))   # vectors of the centre words: the embedding
    U = np.zeros((len(words), DIM))             # vectors of the same words when they act as context
    noise = word_frequency**0.75                # rare words are drawn as negatives a bit more often
    chosen = pairs[rng.integers(len(pairs), size=STEPS)]
    negatives = rng.choice(len(words), size=(STEPS, NEGATIVES), p=noise / noise.sum())
    label = np.r_[1.0, np.zeros(NEGATIVES)]
    losses = np.empty(STEPS)
    for step, (w, c) in enumerate(chosen):
        targets = np.r_[c, negatives[step]]
        p = 1 / (1 + np.exp(-(U[targets] @ V[w])))
        losses[step] = -np.log(np.where(label == 1, p, 1 - p)).sum()
        error = LEARNING_RATE * (p - label)     # the gradient of logistic regression
        pull_on_word = error @ U[targets]
        np.subtract.at(U, targets, np.outer(error, V[w]))
        V[w] -= pull_on_word
    return V, losses


def nearest(vector, exclude, k):
    cosine = unit(V) @ unit(vector)
    best = [i for i in np.argsort(-cosine) if words[i] not in exclude]
    return [(words[i], cosine[i]) for i in best[:k]]


# --- text -> training pairs ----------------------------------------------
sentences = [[w for w in s.split() if w not in STOP_WORDS] for s in CORPUS.replace("\n", " | ").split(" | ")]
words, counts = np.unique([w for s in sentences for w in s], return_counts=True)
index = {w: i for i, w in enumerate(words)}
pairs = np.array([(index[w], index[s[j]]) for s in sentences for i, w in enumerate(s)
                  for j in range(max(0, i - WINDOW), min(len(s), i + WINDOW + 1)) if j != i])
V, losses = train(pairs, counts, np.random.default_rng(SEED))

a, b, c = (V[index[w]] for w in ANALOGY.split())
answers = nearest(unit(a) - unit(b) + unit(c), ANALOGY.split(), 3)

# PCA of the unit vectors: the two directions with the most spread
centred = unit(V) - unit(V).mean(0)
xy = centred @ np.linalg.svd(centred, full_matrices=False)[2][:2].T

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(2, 1, figsize=(9, 9), height_ratios=[4, 1], layout="constrained")
left.axis("off")
grouped = " ".join(members for _, members in GROUPS.values()).split()
groups = GROUPS | {"other": ("0.6", " ".join(w for w in words if w not in grouped))}
for name, (color, members) in groups.items():
    rows = [index[w] for w in members.split()]
    left.scatter(*xy[rows].T, color=color, s=30, label=name)
gap = np.linalg.norm(xy[:, None] - xy, axis=-1) + 9 * np.eye(len(words))
above = xy[:, 1] > xy[gap.argmin(1), 1]         # put each label on the side away from the closest word
for i, w in enumerate(words):
    left.annotate(w, xy[i], xytext=(4, 4 if above[i] else -10), textcoords="offset points", fontsize=8.5)
w1, w2, w3 = ANALOGY.split()
for start, end in [(w2, w1), (w3, answers[0][0])]:
    left.annotate("", xy[index[end]], xy[index[start]], arrowprops=dict(arrowstyle="->", ls="--", ec="0.4"))
left.set_title(f"word vectors in 2-D (PCA); arrows: {w2} → {w1} and {w3} → {answers[0][0]}")
left.legend(ncols=6, loc="upper center", bbox_to_anchor=(0.5, 0.02))
smooth = np.convolve(losses, np.ones(1000) / 1000, "valid")
right.plot(np.arange(len(smooth)) + 1000, smooth)
right.set(title="loss (average of 1000 steps)", xlabel="training step", ylim=(0, None))

print(f"vocabulary       {len(words)} words without the stop words, {len(pairs)} training pairs")
print(f"average loss     {losses[-1000:].mean():.3f} after {STEPS:,} steps")
print(f"nearest to {QUERY}  " + ", ".join(f"{w} {s:.2f}" for w, s in nearest(V[index[QUERY]], [QUERY], 6)))
print(f"{w1} - {w2} + {w3} = " + ", ".join(f"{w} {s:.2f}" for w, s in answers))
plt.show()
