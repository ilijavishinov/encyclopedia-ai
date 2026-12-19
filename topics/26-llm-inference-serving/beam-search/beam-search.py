"""Beam search & min-p sampling.

Searches a tiny word-to-word language model with a beam, then compares how many
tokens min-p, top-p and top-k keep when the temperature rises.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BEAM_WIDTH = 2       # 1 = greedy decoding
ALPHA = 0.0          # length correction, 0 = off
CONFIDENCE = 1.0     # extra logit of the favourite token, 0 to 8
TEMPERATURE = 1.0
MIN_P = 0.1
TOP_P, TOP_K = 0.9, 50
TEMPERATURE_LAST = False   # True: cut first, apply the temperature afterwards

END = "[end]"
MODEL = {            # P(next word | this word); "" is the start of the sentence
    "": {"The": .42, "A": .27, "My": .17, "It": .08, END: .06},
    "The": {"nice": .36, "dog": .33, "old": .31}, "A": {"cat": .6, "dog": .4},
    "My": {"dog": .52, "cat": .48}, "It": {"was": .7, "rained": .3},
    "nice": {"house": .3, "day": .27, "woman": .25, "dog": .18}, "old": {"house": .55, "dog": .45},
    "house": {"was": .6, "is": .4}, "day": {"was": .55, "is": .45}, "woman": {"sat": .5, "slept": .5},
    "dog": {"barked": .42, "sat": .33, "slept": .25}, "cat": {"sat": .72, "slept": .28},
    "barked": {END: .5, "at": .5}, "at": {"me": .6, "us": .4}, "sat": {"on": .84, END: .16},
    "slept": {"on": .55, END: .45}, "on": {"the": .7, "my": .3}, "the": {"mat": .6, "bed": .25, "rug": .15},
    "my": {"bed": .7, "mat": .3}, "was": {"warm": .5, "cold": .3, "old ": .2}, "is": {"warm": .5, "cold": .5},
    "rained": {END: .8, "today": .2},
}


def next_words(words):
    return MODEL.get(words[-1] if words else "", {END: 1.0})


def corrected(score, words):
    """Divide by the length penalty of Wu et al. (2016). The end token counts as a word."""
    return score / ((5 + len(words)) / 6) ** ALPHA


def beam_search(width):
    """Returns the best finished sentence and, for every step, all candidates from best to worst."""
    live, finished, history = [(0.0, ())], [], []
    while live:
        candidates = [(score + np.log(p), (*words, w))
                      for score, words in live for w, p in next_words(words).items()]
        candidates.sort(key=lambda c: -c[0])
        kept = candidates[:width - len(finished)]          # finished sentences keep their slot
        history.append((candidates, len(kept)))
        finished += [c for c in kept if c[1][-1] == END]
        live = [c for c in kept if c[1][-1] != END]
    return max(finished, key=lambda c: corrected(*c)), history


def every_sentence(score=0.0, words=()):
    for w, p in next_words(words).items():
        if w == END:
            yield score + np.log(p), (*words, w)
        else:
            yield from every_sentence(score + np.log(p), (*words, w))


def text(words):
    return " ".join(w.strip() for w in words[:-1]) or "(empty)"


# --- min-p, top-p and top-k on a made-up vocabulary of 5,000 tokens -----
token_rank = np.arange(1, 5001)
logits = -1.1 * np.log(token_rank)
logits[0] += CONFIDENCE


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def tokens_kept(temperature):
    p = softmax(logits / (1 if TEMPERATURE_LAST else temperature))    # already sorted from high to low
    return (p >= MIN_P * p[0]).sum(), np.searchsorted(p.cumsum(), TOP_P) + 1, TOP_K


# --- compute ------------------------------------------------------------
(best_score, best_words), history = beam_search(BEAM_WIDTH)
widths = np.arange(1, 9)
returned = [beam_search(k)[0] for k in widths]
exact = max(every_sentence())
p = softmax(logits / TEMPERATURE)
n_min, n_top_p, _ = tokens_kept(TEMPERATURE)
temperatures = np.linspace(0.5, 3, 26)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["tree", "tree"], ["width", "width"], ["cut", "temp"]], figsize=(9, 9),
                             height_ratios=[1.6, 0.8, 1.3], layout="constrained")
rows = BEAM_WIDTH + 4
for t, (candidates, n_kept) in enumerate(history):
    parents = [c[1] for c in history[t - 1][0]] if t else []
    for i, (score, words) in enumerate(candidates[:rows]):
        winner = words == best_words[:t + 1]
        color = "C1" if winner else "C0" if i < n_kept else "0.75"
        if t:
            ax["tree"].plot([t + 0.3, t + 0.7], [parents.index(words[:-1]), i], color=color,
                            lw=2.5 if winner else 1)
        ax["tree"].text(t + 1, i, words[-1].strip(), ha="center", va="center", fontsize=9,
                        bbox=dict(boxstyle="round", fc="white", ec=color, lw=2 if winner else 1))
ax["tree"].set(title=f"beam width {BEAM_WIDTH}: kept (blue), dropped (grey), returned (orange)",
               xlabel="step", xlim=(0.5, max(7, len(history)) + 0.5), ylim=(rows - 0.5, -0.6), yticks=[])
ax["tree"].grid(False)

scores = [s for s, _ in returned]
ax["width"].axhline(exact[0], color="k", ls="--", label="most probable of all sentences")
ax["width"].plot(widths, scores, "o-", label=f"returned sentence, α = {ALPHA}")
for k, (s, words) in zip(widths, returned):
    ax["width"].annotate(f"{len(words) - 1} words", (k, s), (0, -14), textcoords="offset points",
                         ha="center", fontsize=8)
ax["width"].set(xlabel="beam width k", ylabel="log-probability", ylim=(-5, -2.5))
ax["width"].legend(loc="lower right")

ax["cut"].loglog(token_rank, p, "k")
bar = p[0] * MIN_P ** (1 / TEMPERATURE if TEMPERATURE_LAST else 1)
ax["cut"].axhline(bar, color="C0", label=f"min-p keeps {n_min}")
ax["cut"].axvline(n_top_p + 0.5, color="C1", ls="--", label=f"top-p keeps {n_top_p}")
ax["cut"].axvline(TOP_K + 0.5, color="C2", ls="--", label=f"top-k keeps {TOP_K}")
ax["cut"].set(title="where each rule cuts", xlabel="token, sorted by probability", ylabel="probability")
ax["cut"].legend(loc="lower left")
kept_at = np.array([tokens_kept(T) for T in temperatures])
for counts, name, color in zip(kept_at.T, ["min-p", "top-p", "top-k"], ["C0", "C1", "C2"]):
    ax["temp"].semilogy(temperatures, counts, color=color, label=name)
ax["temp"].set(title="temperature changes the size of the set", xlabel="temperature", ylabel="tokens kept")
ax["temp"].legend(loc="lower right")

print(f"beam width {BEAM_WIDTH} returns   {text(best_words)}  ({np.exp(best_score):.2%})")
print(f"greedy returns         {text(returned[0][1])}  ({np.exp(scores[0]):.2%})")
print(f"most probable of all   {text(exact[1])}  ({np.exp(exact[0]):.2%})")
print(f"tokens kept            min-p {n_min}, top-p {n_top_p}, top-k {TOP_K}")
plt.show()
