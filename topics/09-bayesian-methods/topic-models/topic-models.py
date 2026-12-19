"""Topic models: latent Dirichlet allocation with collapsed Gibbs sampling.

Simulates documents that mix four themes, then finds the themes again from the words alone, by
reassigning one word at a time to a topic that suits both its document and the word itself.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TOPICS = 4           # number of topics K in the model, 2 to 6
TRUE_ALPHA = 0.2     # how mixed the simulated documents are, 0.05 to 2
ALPHA = 0.1          # the model's prior on document mixtures, 0.01 to 2
BETA = 0.05          # the model's prior on topic vocabularies, 0.005 to 1
SWEEPS = 50          # passes over all words
SEED = 1

THEMES = {
    "sports": "goal match team coach league score player stadium",
    "food": "recipe flour oven sauce garlic bake salad spice",
    "space": "orbit rocket planet moon galaxy launch star comet",
    "music": "guitar chord melody drum concert album tempo singer",
    "filler": "today great new people time really",
}
VOCABULARY = " ".join(THEMES.values()).split()
V = len(VOCABULARY)
DOCS, LENGTH = 120, 40
rng = np.random.default_rng(SEED)


def write_documents():
    """Each document has its own mix of the four themes; 15% of its words are filler."""
    mix = rng.dirichlet([TRUE_ALPHA] * 4, DOCS)
    mix = mix[mix.argmax(axis=1).argsort(kind="stable")]        # sorted by main theme, only for the plot
    theme = np.array([rng.choice(4, LENGTH, p=m) for m in mix])
    words = 8 * theme + rng.integers(0, 8, (DOCS, LENGTH))
    filler = rng.uniform(size=words.shape) < 0.15
    return np.where(filler, 32 + rng.integers(0, 6, words.shape), words)


def start(words):
    """Random topics for all words, and the three count tables."""
    z = rng.integers(0, TOPICS, words.shape)
    n_dk = np.array([np.bincount(row, minlength=TOPICS) for row in z])  # words of document d in topic k
    n_wk = np.zeros((V, TOPICS), int)                                   # times word w is in topic k
    np.add.at(n_wk, (words, z), 1)
    return z, n_dk, n_wk, n_wk.sum(axis=0)


def sweep(words, z, n_dk, n_wk, n_k):
    """Reassign every word once, given the topics of all other words."""
    dice = rng.uniform(size=words.shape)
    for d in range(len(words)):
        in_doc = n_dk[d]
        for n, w in enumerate(words[d]):
            in_word, old = n_wk[w], z[d, n]
            in_doc[old] -= 1; in_word[old] -= 1; n_k[old] -= 1          # take the word out
            score = (in_doc + ALPHA) * (in_word + BETA) / (n_k + V * BETA)
            total = score.cumsum()
            new = total.searchsorted(dice[d, n] * total[-1])            # draw a topic, odds = score
            in_doc[new] += 1; in_word[new] += 1; n_k[new] += 1
            z[d, n] = new


def estimates():
    """Document mixtures theta (documents x topics) and vocabularies phi (words x topics)."""
    theta = (n_dk + ALPHA) / (n_dk.sum(axis=1, keepdims=True) + TOPICS * ALPHA)
    return theta, (n_wk + BETA) / (n_k + V * BETA)


def log_likelihood():
    theta, phi = estimates()
    return np.log(np.einsum("dk,dnk->dn", theta, phi[words])).mean()


# --- compute ------------------------------------------------------------
words = write_documents()
z, n_dk, n_wk, n_k = start(words)
history = [log_likelihood()]
for _ in range(SWEEPS):
    sweep(words, z, n_dk, n_wk, n_k)
    history.append(log_likelihood())
theta, phi = estimates()

# --- draw ---------------------------------------------------------------
theme_of = [name for name, text in THEMES.items() for _ in text.split()]
colors = dict(zip(THEMES, ["C0", "C1", "C2", "C3", "0.6"]))
topic_colors = ["C6", "C4", "C5", "C7", "0.3", "0.7"]      # the order of the topics is arbitrary
fig = plt.figure(figsize=(9.5, 8), layout="constrained")
upper, middle, lower = fig.subfigures(3, 1, height_ratios=[1.35, 1, 0.9])
upper.suptitle("learned topics: top words (colour = true theme of the word)", fontsize=11)
top_words = phi.argsort(axis=0)[::-1][:8]
for k, ax in enumerate(upper.subplots(1, TOPICS, sharex=True)):
    best = top_words[:, k]
    ax.barh(range(8), phi[best, k], color=[colors[theme_of[w]] for w in best], alpha=0.45)
    for i, w in enumerate(best):
        ax.text(0.003, i, VOCABULARY[w], va="center", fontsize=9)
    ax.set(yticks=[], ylim=(7.5, -0.5), xlabel="probability")
    ax.set_title(f"topic {k + 1}", color=topic_colors[k])
upper.legend([plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.45) for c in colors.values()], colors,
             loc="outside lower center", ncols=5)

shown = np.arange(40) * DOCS // 40
ax = middle.subplots()
for k in range(TOPICS):
    ax.bar(range(40), theta[shown, k], 0.84, bottom=theta[shown, :k].sum(axis=1), color=topic_colors[k],
           label=f"topic {k + 1}")
ax.set(title="topic mixtures of 40 documents, sorted by their true main theme", xticks=[], ylim=(0, 1),
       xlim=(-0.6, 39.6))
ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
ax = lower.subplots()
ax.plot(history, color="C6")
ax.set(title="fit during sampling", xlabel="sweep", ylabel="log-likelihood per word")

print(f"{DOCS} documents × {LENGTH} words, vocabulary {V}, {SWEEPS} sweeps")
print(f"average log-likelihood per word   {history[0]:.3f} at the start, {history[-1]:.3f} at the end")
for k in range(TOPICS):
    top = " ".join(VOCABULARY[w] for w in top_words[:, k])
    print(f"topic {k + 1} ({n_k[k] / words.size:.0%} of words): {top}")
plt.show()
