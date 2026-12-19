"""Contextual embeddings: from ELMo to BERT.

Trains a tiny masked language model (one attention layer, hand-written gradients) on
generated sentences, then maps every occurrence of one ambiguous word.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
WORD = "bank"         # bank, bat, mouse, spring
CONTEXT = 1.0         # how much context is mixed into the vector (0 = static vector)
SENTENCE = ""         # your own sentence with the word; empty = the page's first example
STEPS = 1000          # training steps of 8 sentences
DIM = 16
SEED = 3

TOPICS = {            # nouns; verbs; adjectives. Each ambiguous word is a noun of two topics
    "money": "bank loan account interest cash clerk manager;pays lends counts owes;rich monthly cheap",
    "river": "bank boat fish water reeds canoe mud;floods crosses reaches carries;muddy grassy deep",
    "sport": "bat ball player team match captain coach;hits throws wins misses;fast heavy loud",
    "animals": "bat cave owl moth insect wing forest;hunts hears eats follows;dark small blind",
    "computer": "mouse screen keyboard cursor laptop button icon;clicks moves opens controls;wireless digital bright",
    "farm": "mouse cat cheese barn grain hole farmer;chases nibbles catches hides;grey hungry old",
    "season": "spring winter flower tulip stork garden rain;ends begins warms brings;warm early green",
    "metal": "spring clock lid mattress screw door lever;pushes holds closes bends;steel coiled rusty"}
SENSES = {"bank": ("money", "river"), "bat": ("sport", "animals"), "mouse": ("computer", "farm"),
          "spring": ("season", "metal")}
PATTERNS = ["the A N V the N", "the N of the N V the A N", "a N and a A N near the N", "the N V the N with the N",
            "the A N and the N V the N"]
EXAMPLE = {"bank": "the clerk of the bank counts the cash", "bat": "the captain hits the ball with the heavy bat",
           "mouse": "the cat chases the mouse near the keyboard", "spring": "the rusty spring pushes the door"}
FUNCTION_WORDS = "the a of and near with".split()
POOLS = {t: [group.split() for group in text.split(";")] for t, text in TOPICS.items()}
VOCAB = ["[pad]", "[mask]"] + sorted({w for pool in POOLS.values() for g in pool for w in g}) + FUNCTION_WORDS
ID = {w: i for i, w in enumerate(VOCAB)}
LENGTH, MASK = 10, 1
rng = np.random.default_rng(SEED)


def sentence(word, sense, must_occur=True):
    nouns, verbs, adjectives = POOLS[SENSES[word][sense]]
    pattern = PATTERNS[rng.integers(len(PATTERNS))].split()
    others = list(rng.permutation([n for n in nouns if n != word]))
    slots = [i for i, x in enumerate(pattern) if x == "N"]
    here = slots[rng.integers(len(slots))] if must_occur or rng.random() < 0.4 else -1
    pick = {"N": others.pop, "V": lambda: verbs[rng.integers(4)], "A": lambda: adjectives[rng.integers(3)]}
    return [word if i == here else pick[x]() if x in pick else x for i, x in enumerate(pattern)]


def encode(sentences):
    return np.array([[ID[w] for w in s] + [0] * (LENGTH - len(s)) for s in sentences])


def forward(ids, at):
    """Contextual vector of the word at position `at` in every sentence: own vector + weighted messages."""
    rows = np.arange(len(ids))
    X = E[ids]                                                     # sentences x positions x DIM
    q, K, V = X[rows, at] @ Wq, X @ Wk, X @ Wv
    score = np.einsum("bd,bpd->bp", q, K) / np.sqrt(DIM)
    score[ids == 0] = score[rows, at] = -1e9                       # ignore padding and the word itself
    A = np.exp(score - score.max(1, keepdims=True))
    A /= A.sum(1, keepdims=True)
    context = np.einsum("bp,bpd->bd", A, V)
    return X, q, K, V, A, context, X[rows, at] + context


def guess(h):
    z = h @ E.T + bias
    z[:, :2] = -1e9
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def train_step(step):
    """Hide one content word per sentence, guess it, backpropagate, one Adam step."""
    batch = [sentence(list(SENSES)[rng.integers(4)], rng.integers(2), False) for _ in range(8)]
    ids, rows = encode(batch), np.arange(8)
    at = np.array([rng.choice([i for i, w in enumerate(s) if w not in FUNCTION_WORDS]) for s in batch])
    target, u = ids[rows, at].copy(), rng.random(8)
    ids[rows, at] = np.where(u < 0.6, MASK, np.where(u < 0.85, rng.integers(2, len(VOCAB), 8), target))
    X, q, K, V, A, _, h = forward(ids, at)
    p = guess(h)
    loss = -np.log(p[rows, target]).mean()
    p[rows, target] -= 1                                           # gradient of the loss in the scores
    dh = p @ E
    value = np.einsum("bpd,bd->bp", V, dh)                         # how much each message would raise the loss
    ds = A * (value - (A * value).sum(1, keepdims=True)) / np.sqrt(DIM)
    dq = np.einsum("bp,bpd->bd", ds, K)
    dK, dV = ds[:, :, None] * q[:, None], A[:, :, None] * dh[:, None]
    dX = dK @ Wk.T + dV @ Wv.T
    dX[rows, at] += dh + dq @ Wq.T
    gE = p.T @ h
    np.add.at(gE, ids, dX)
    grads = [gE, X[rows, at].T @ dq, np.einsum("bpi,bpj->ij", X, dK), np.einsum("bpi,bpj->ij", X, dV), p.sum(0)]
    for w, g, m, v in zip(params, grads, mean, var):
        m += 0.1 * (g / 8 - m)
        v += 0.01 * ((g / 8)**2 - v)
        w -= 0.01 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.99**step)) + 1e-6)
    return loss


def occurrences(word):
    ids = encode([s for s, _ in TEST[word]])
    X, *_, context, _ = forward(ids, (ids == ID[word]).argmax(1))
    return E[ID[word]] + CONTEXT * context


def sense_test(H, senses):
    """Split the occurrences into two clusters (k-means) without looking at the senses. Do they agree?"""
    best = (np.inf, 0.5)
    for r in range(6):
        centres = H[[r * 7, (r * 7 + 31) % len(H)]]
        for _ in range(12):
            D = ((H[:, None] - centres)**2).sum(2)
            group = D.argmin(1)
            centres = np.array([H[group == k].mean(0) if (group == k).any() else centres[k] for k in (0, 1)])
        agree = np.mean(group == senses)
        best = min(best, (D.min(1).sum(), max(agree, 1 - agree)))
    return best[1] if CONTEXT > 0 else 0.5


# --- train --------------------------------------------------------------
TEST = {w: [(sentence(w, i % 2), i % 2) for i in range(60)] for w in SENSES}
senses = np.arange(60) % 2
E = rng.normal(0, 0.1, (len(VOCAB), DIM))
Wq, Wk, Wv = rng.normal(0, 0.15, (3, DIM, DIM))
bias = np.zeros(len(VOCAB))
params = [E, Wq, Wk, Wv, bias]
mean, var = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
history = []
for step in range(1, STEPS + 1):
    loss = train_step(step)
    if step % 50 == 0:
        history.append((step, loss, sense_test(occurrences(WORD), senses)))

# --- look at the ambiguous word -------------------------------------------
H = occurrences(WORD)
mine = (SENTENCE or EXAMPLE[WORD]).split()
ids, at = encode([mine]), np.array([mine.index(WORD)])
X, *_, A, context, _ = forward(ids, at)
own = E[ID[WORD]] + CONTEXT * context[0]
ids[0, at] = MASK
fits = guess(forward(ids, at)[-1])[0]
fits[[ID[w] for w in FUNCTION_WORDS]] = 0
unit = H / np.linalg.norm(H, axis=1, keepdims=True)
cos, same = unit @ unit.T, senses[:, None] == senses
off = ~np.eye(60, dtype=bool)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["map", "map"], ["attention", "fits"], ["test", "test"]], figsize=(8.5, 9),
                             height_ratios=[2, 1, 0.9], layout="constrained")
centre = H.mean(0)
axes = np.linalg.svd(H - centre)[2][:2]                            # principal components
static = (E[ID[WORD]] - centre) @ axes.T
for s, color in [(0, "C3"), (1, "C0")]:
    ax["map"].scatter(*((H[senses == s] - centre) @ axes.T).T, color=color, s=28, label=f"{WORD}: {SENSES[WORD][s]}")
ax["map"].scatter(*static, color="k", s=45, label=f'static vector of "{WORD}"')
ax["map"].scatter(*((own - centre) @ axes.T), color="C7", marker="*", s=160, label=" ".join(mine))
ax["map"].set(title=f'60 occurrences of "{WORD}"', xlabel="principal component 1", ylabel="principal component 2")
ax["map"].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=4)
ax["attention"].bar(range(len(mine)), A[0, :len(mine)], color="C1")
ax["attention"].set_xticks(range(len(mine)), mine, rotation=40)
ax["attention"].set_title(f'whom does "{WORD}" listen to?')
top = fits.argsort()[::-1][:6]
ax["fits"].barh([VOCAB[i] for i in top], fits[top], color="C2")
ax["fits"].invert_yaxis()
ax["fits"].set_title("hide the word: what fits here?")
steps, losses, accuracy = np.array(history).T
ax["test"].plot(steps, accuracy, "C6", lw=2.5)
ax["test"].axhline(0.5, color="0.5", ls="--")
ax["test"].set(title="two clusters = two senses?", xlabel="training steps", ylabel="agreement", ylim=(0.4, 1.05))

print(f"loss                    {losses[-4:].mean():.2f} after {STEPS} steps")
print(f"same sense: cosine      {cos[same & off].mean():.2f}")
print(f"different sense: cosine {cos[~same].mean():.2f}")
print(f"sense test              {accuracy[-1]:.0%}")
print("what fits:", ", ".join(f"{VOCAB[i]} {fits[i]:.0%}" for i in top))
plt.show()
