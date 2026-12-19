"""Next-token prediction & teacher forcing.

Trains a small neural language model on an invented language with known
probabilities, then compares guessing the next word (with the true text given)
with writing whole sentences alone.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CONTEXT = 6          # how many previous words the model can see (1 to 8)
SENTENCES = 3162     # size of the training text (10 to 10000)
STEPS = 1500
SEED = 5
HIDDEN, BATCH, LEARNING_RATE = 32, 64, 0.01

WORDS = ("start the old small cat cats dog dogs owl owls near behind "
         "sleeps sleep runs run sings sing quietly loudly .").split()
ID = {w: i for i, w in enumerate(WORDS)}
V, MAX_LEN = len(WORDS), 9


# --- the language: every possible sentence with its probability ---------
def all_sentences():
    favourite = [[.6, .3, .1], [.3, .6, .1], [.3, .1, .6]]        # cat sleeps, dog runs, owl sings
    adverb = [[.5, .4, .1], [.5, .25, .25], [.5, .1, .4]]
    places = [([], .4)] + [([w, "the", n], .05) for w in ("near", "behind") for n in WORDS[4:10]]
    for adjective, p_adj in [([], .6), (["old"], .2), (["small"], .2)]:
        for n, noun in enumerate(WORDS[4:10]):
            for place, p_place in places:
                for v in range(3):
                    verb = WORDS[12 + 2 * v + n % 2]              # the verb agrees with the FIRST noun
                    for extra, p_extra in zip(([], ["quietly"], ["loudly"]), adverb[v]):
                        words = ["the", *adjective, noun, *place, verb, *extra, "."]
                        yield [ID[w] for w in words], p_adj / 6 * p_place * favourite[n // 2][v] * p_extra


sentences, p_sentence = zip(*all_sentences())
p_prefix = {}                                                     # probability of every sentence beginning
for s, p in zip(sentences, p_sentence):
    for t in range(len(s) + 1):
        p_prefix[tuple(s[:t])] = p_prefix.get(tuple(s[:t]), 0) + p
prefixes = [x for x in p_prefix if not x or x[-1] != ID["."]]
weight = np.array([p_prefix[x] for x in prefixes])
truth = np.array([[p_prefix.get((*x, w), 0) for w in range(V)] for x in prefixes]) / weight[:, None]


def context(prefix):
    """The last CONTEXT words, filled up with 'start' on the left."""
    return ([0] * CONTEXT + list(prefix))[-CONTEXT:]


# --- the model: context words -> tanh layer -> softmax over the vocabulary
rng = np.random.default_rng(SEED)
E, b = rng.normal(0, .25, (CONTEXT, V, HIDDEN)), np.zeros(HIDDEN)
U, c = rng.normal(0, .1, (HIDDEN, V)), np.zeros(V)
slots = np.arange(CONTEXT)


def forward(ctx):
    h = np.tanh(E[slots, ctx].sum(1) + b)
    z = h @ U + c
    p = np.exp(z - z.max(1, keepdims=True))
    return h, p / p.sum(1, keepdims=True)


every_context = np.array([context(x) for x in prefixes])


def exact_loss():
    return -(weight[:, None] * truth * np.log(forward(every_context)[1])).sum() / weight.sum()


# --- train with teacher forcing: the context is always the true text -----
chosen = rng.choice(len(sentences), SENTENCES, p=p_sentence)
pairs = [(context(sentences[i][:t]), sentences[i][t]) for i in chosen for t in range(len(sentences[i]))]
X, y = np.array([q[0] for q in pairs]), np.array([q[1] for q in pairs])
params = [E, b, U, c]
m, v = [np.zeros_like(q) for q in params], [np.zeros_like(q) for q in params]
history, running = [(0, exact_loss(), np.nan)], None
for step in range(1, STEPS + 1):
    i = rng.integers(len(X), size=BATCH)
    h, p = forward(X[i])
    loss = -np.log(p[np.arange(BATCH), y[i]]).mean()
    running = loss if running is None else .95 * running + .05 * loss
    p[np.arange(BATCH), y[i]] -= 1                                # prediction minus truth = gradient at the scores
    dz = p / BATCH
    dh = (dz @ U.T) * (1 - h**2)
    dE = np.zeros_like(E)
    np.add.at(dE, (slots[None], X[i]), dh[:, None, :])
    for q, g, mi, vi in zip(params, [dE, dh.sum(0), h.T @ dz, dz.sum(0)], m, v):   # Adam
        mi += .1 * (g - mi)
        vi += .001 * (g**2 - vi)
        q -= LEARNING_RATE * (mi / (1 - .9**step)) / (np.sqrt(vi / (1 - .999**step)) + 1e-8)
    if step % 20 == 0:
        history.append((step, exact_loss(), running))

# --- guessing with the true text given, against writing alone -------------
P = forward(every_context)[1]
floor = -(weight * np.where(truth > 0, truth * np.log(np.where(truth > 0, truth, 1)), 0).sum(1)).sum() / weight.sum()
allowed = (P * (truth > 0)).sum(1)                                # probability of a word the grammar allows
length = np.array([len(x) for x in prefixes])
per_position = [np.average(allowed[length == t], weights=weight[length == t]) for t in range(MAX_LEN)]
reach = {(): 1.0}                                                 # chance that the model itself writes this beginning
for x, row in zip(prefixes, P):
    for w in np.flatnonzero([(*x, w) in p_prefix for w in range(V)]):
        reach[(*x, int(w))] = reach[x] * row[w]
alive = [sum(r for x, r in reach.items() if len(x) == t or (len(x) < t and x and x[-1] == ID["."]))
         for t in range(1, MAX_LEN + 1)]

# --- draw ---------------------------------------------------------------
example = "the dogs near the cat run loudly .".split()
fig, ax = plt.subplot_mosaic([["words", "words"], ["loss", "alone"]], figsize=(9, 6.5), layout="constrained")
rows = [prefixes.index(tuple(ID[w] for w in example[:t])) for t in range(len(example))]
target = [ID[w] for w in example]
x = np.arange(len(example))
ax["words"].bar(x, P[rows, target], .6, label="model")
ax["words"].hlines(truth[rows, target], x - .4, x + .4, color="k", lw=2, label="best possible")
ax["words"].set_xticks(x, example)
ax["words"].set(title="probability given to the true next word (true text given)", ylabel="probability", ylim=(0, 1.25))
ax["words"].legend(ncols=2, loc="upper center")
steps, whole, train = np.array(history).T
ax["loss"].plot(steps, train, color="C3", label="training sentences")
ax["loss"].plot(steps, whole, lw=2, label="whole language")
ax["loss"].axhline(floor, color="k", ls="--", label="floor H")
ax["loss"].set(title="loss", xlabel="training step", ylabel="nats per token", ylim=(0, None))
ax["loss"].legend()
ax["alone"].plot(range(1, MAX_LEN + 1), per_position, color="C2", label="next word, given the true text")
ax["alone"].plot(range(1, MAX_LEN + 1), alive, "o-", color="C7", label="writing alone, all words so far")
ax["alone"].set(title="share without a mistake", xlabel="words written", ylim=(0, 1.05))
ax["alone"].legend(loc="lower left")

print(f"loss on the whole language      {whole[-1]:.3f}   (floor {floor:.3f}, lowest seen {whole.min():.3f})")
print(f"loss on the training sentences  {train[-1]:.3f}")
print(f"perplexity                      {np.exp(whole[-1]):.2f}   (floor {np.exp(floor):.2f})")
print(f"single guess allowed            {np.average(allowed, weights=weight):.1%}")
print(f"whole sentence written alone    {alive[-1]:.1%} correct")
plt.show()
