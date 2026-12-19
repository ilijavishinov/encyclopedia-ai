"""Masked language modelling: guess hidden words from both sides.

Trains small two-sided networks on an invented language, each with another
mask rate, and compares them with the best possible answers.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MASK_RATE = 0.15     # share of words picked in training
STEPS = 300          # training steps of 16 sentences each
RECIPE = "80/10/10"  # "80/10/10" or "always [MASK]"
GAPS = [1]           # hidden words of the example sentence, e.g. [1] or [1, 5]
SEED = 3
COMPARE = [0.05, 0.1, 0.15, 0.3, 0.5, 0.7, 0.9]
REACH, HIDDEN, BATCH = 4, 32, 16   # the network sees 4 words on each side

WORDS = ("- the old small cat cats dog dogs owl owls near behind "
         "sleeps sleep runs run sings sing quietly loudly .").split()
ID = {w: i for i, w in enumerate(WORDS)}
V, LENGTH = len(WORDS), 9
MASK = V             # one extra input token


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


pairs = list(all_sentences())
S = np.zeros((len(pairs), LENGTH), int)                           # 0 = empty place after the end
for i, (s, _) in enumerate(pairs):
    S[i, :len(s)] = s
p_sentence = np.array([p for _, p in pairs])
n_words = (S > 0).sum(1)


# --- best possible answers: look through all sentences that fit -----------
def ideal(sentence, gaps, j, left_only=False):
    """Distribution of word j when the words in `gaps` are hidden."""
    seen = [t for t in range(j if left_only else LENGTH) if t != j and t not in gaps]
    fits = (S[:, seen] == sentence[seen]).all(1) & (S[:, j] > 0)
    if not left_only:
        fits &= n_words == (sentence > 0).sum()
    p = np.bincount(S[fits, j], p_sentence[fits], V)
    return p / p.sum()


def entropy(p):
    return -(p[p > 0] * np.log(p[p > 0])).sum()


def best_single_gap_loss():
    groups = {}
    for s, p in zip(S, p_sentence):
        for j in range((s > 0).sum()):
            key = (*s[:j], -1, *s[j + 1:])
            groups.setdefault(key, np.zeros(V))[s[j]] += p
    total = sum(q.sum() for q in groups.values())
    return sum(q.sum() * entropy(q / q.sum()) for q in groups.values()) / total


# --- the network: window of words -> tanh layer -> softmax -----------------
slots = np.arange(2 * REACH + 1)


def windows(x):
    """For every position: the words from REACH to the left until REACH to the right."""
    padded = np.pad(x, ((0, 0), (REACH, REACH)))
    return np.stack([padded[:, o:o + LENGTH] for o in slots], -1)


def forward(params, w):
    E, b, U, c = params
    h = np.tanh(E[slots, w].sum(-2) + b)
    z = h @ U + c
    p = np.exp(z - z.max(-1, keepdims=True))
    return h, p / p.sum(-1, keepdims=True)


def damage(x, rate, rng):
    picked = (rng.random(x.shape) < rate) & (x > 0)
    seen, u = x.copy(), rng.random(x.shape)
    if RECIPE == "80/10/10":
        seen[picked & (u < .8)] = MASK
        swap = picked & (u >= .8) & (u < .9)                      # the last 10% stay as they are
        seen[swap] = rng.integers(1, V, swap.sum())
    else:
        seen[picked] = MASK
    return seen, picked


def train(rate, rng):
    params = [rng.normal(0, .2, (len(slots), V + 1, HIDDEN)), np.zeros(HIDDEN),
              rng.normal(0, .1, (HIDDEN, V)), np.zeros(V)]
    m, v = [np.zeros_like(q) for q in params], [np.zeros_like(q) for q in params]
    for step in range(1, STEPS + 1):
        x = S[rng.choice(len(S), BATCH, p=p_sentence)]
        seen, picked = damage(x, rate, rng)
        if not picked.any():
            continue
        w, y = windows(seen)[picked], x[picked]
        h, p = forward(params, w)
        p[np.arange(len(y)), y] -= 1                              # graded at the picked positions only
        dz = p / len(y)
        dh = (dz @ params[2].T) * (1 - h**2)
        dE = np.zeros_like(params[0])
        np.add.at(dE, (slots[None], w), dh[:, None, :])
        lr = .01 * max(.1, 1 - step / STEPS)
        for q, g, mi, vi in zip(params, [dE, dh.sum(0), h.T @ dz, dz.sum(0)], m, v):   # Adam
            mi += .1 * (g - mi)
            vi += .001 * (g**2 - vi)
            q -= lr * (mi / (1 - .9**step)) / (np.sqrt(vi / (1 - .999**step)) + 1e-8)
    return params


def true_word_probability(params, hide):
    """P(true word) at every place, with that one word hidden (or nothing hidden)."""
    out = np.zeros(S.shape)
    for j in range(LENGTH):
        x = S.copy()
        if hide:
            x[:, j] = MASK
        out[:, j] = forward(params, windows(x)[:, j])[1][np.arange(len(S)), S[:, j]]
    return out


weights = p_sentence[:, None] * (S > 0)
weights /= weights.sum()
nets = {r: train(r, np.random.default_rng(SEED)) for r in sorted({*COMPARE, MASK_RATE})}
loss = {r: -(weights * np.log(true_word_probability(q, True) + 1e-12)).sum() for r, q in nets.items()}
visible = (weights * true_word_probability(nets[MASK_RATE], False)).sum()
floor = best_single_gap_loss()

# how hard the gaps are at each mask rate: exact answers, averaged over 150 random sentences
rng = np.random.default_rng(SEED)
grid, extra = np.linspace(0, 1, 11), np.zeros(11)
for i in rng.choice(len(S), 150, p=p_sentence):
    s, u, j = S[i], rng.random(LENGTH), rng.integers(n_words[i])
    hard = [entropy(ideal(s, {t for t in range(n_words[i]) if u[t] < r} | {j}, j)) for r in grid]
    extra += (np.array(hard) - hard[0]) / 150

# --- draw ---------------------------------------------------------------
words = "the cat near the dogs sleeps quietly .".split()
example = np.array([ID[w] for w in words] + [0] * (LENGTH - len(words)))
seen, j = example.copy(), GAPS[0]
seen[GAPS] = MASK
guess = forward(nets[MASK_RATE], windows(seen[None])[0, j])[1]
both, left = ideal(example, set(GAPS), j), ideal(example, set(GAPS), j, left_only=True)
order = np.argsort(-np.maximum(np.maximum(both, left), guess))[:8]

fig, (top, low) = plt.subplots(2, 1, figsize=(8.5, 7), layout="constrained")
for shift, p, color, name in [(-.27, left, "C3", "best from the left side only"), (0, guess, "C0", "trained network"),
                              (.27, both, "0.6", "best from both sides")]:
    top.bar(np.arange(8) + shift, p[order], .25, color=color, label=name)
top.set_xticks(range(8), [WORDS[w] for w in order])
top.set(title=" ".join("[MASK]" if t in GAPS else w for t, w in enumerate(words)), ylabel="probability in the gap")
top.legend()
low.plot(COMPARE, [loss[r] for r in COMPARE], "o-", label=f"networks after {STEPS} steps, tested on single gaps")
low.plot(MASK_RATE, loss[MASK_RATE], "o", ms=12, mfc="none", color="C6", label="your mask rate")
low.plot(grid, floor + extra, color="C1", label="best possible at this mask rate")
low.axhline(floor, color="k", ls="--", label="best possible on single gaps")
low.set(title="too few exercises on the left, too few clues on the right", xlabel="mask rate", ylabel="nats per gap")
low.legend()

print(f"best possible on single gaps   {floor:.3f}")
for r in COMPARE:
    print(f"mask rate {r:4.0%}                 {loss[r]:.3f}")
print(f"nothing hidden: {visible:.0%} on the right word (trained at {MASK_RATE:.0%}, {RECIPE})")
print(f"entropy of the gap: left side {entropy(left):.2f}, both sides {entropy(both):.2f}")
plt.show()
