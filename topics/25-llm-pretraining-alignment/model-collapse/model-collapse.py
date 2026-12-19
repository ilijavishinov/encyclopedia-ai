"""Model collapse: train each model on the texts of the previous one.

A "model" is the table of word frequencies in its training text. Compares the
simulated error with the exact formula and counts the words that are forgotten.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
KEEP_OLD = False      # False: train only on the newest texts, True: on all texts so far
HUMAN_SHARE = 0.0     # share of fresh human text in each generation (0 to 0.5)
WORDS = 1000          # words written and read per generation (300 to 10000)
TEMPERATURE = 1.0     # below 1 the models prefer their likeliest words
SHOWN = 20            # generation drawn in the upper plot (1 to 60)
SEED = 1

VOCABULARY, GENERATIONS, RUNS = 200, 60, 20
human = 1 / (np.arange(VOCABULARY) + 2.0)                    # few common words, many rare ones
human /= human.sum()
rng = np.random.default_rng(SEED)


def one_run():
    """Word frequencies of every generation, one row each."""
    counts = rng.multinomial(WORDS, human)                   # generation 1 reads only human text
    fresh = round(WORDS * HUMAN_SHARE)
    history = []
    for _ in range(GENERATIONS):
        model = counts / counts.sum()                        # training = counting
        history.append(model)
        writes = model ** (1 / TEMPERATURE)
        new = rng.multinomial(WORDS - fresh, writes / writes.sum()) + rng.multinomial(fresh, human)
        counts = counts + new if KEEP_OLD else new
    return np.array(history)


def formula(keep_old, share):
    """Expected squared distance from the human frequencies (exact for temperature 1)."""
    spread = 1 - (human**2).sum()
    d = [spread / WORDS]                                     # generation 1: pure sampling error
    for t in range(2, GENERATIONS + 1):
        noise = (share * spread + (1 - share) * (spread - d[-1])) / WORDS
        if keep_old:                                         # the new texts are 1/t of the pile
            d.append(((t - share) / t) ** 2 * d[-1] + noise / t**2)
        else:
            d.append((1 - share) ** 2 * d[-1] + noise)
    return np.array(d)


runs = np.array([one_run() for _ in range(RUNS)])            # run, generation, word
error = ((runs - human) ** 2).sum(2).mean(0)
start = formula(False, 0)[0]
known = (runs > 0).mean(0)                                   # share of runs in which a word is still known
common, rare = known[:, :100].mean(1), known[:, 100:].mean(1)

# --- draw ---------------------------------------------------------------
t = np.arange(1, GENERATIONS + 1)
fig, ax = plt.subplot_mosaic([["words", "words"], ["error", "known"]], figsize=(9, 7), layout="constrained")
model = runs[0, SHOWN - 1]
rank = np.arange(1, VOCABULARY + 1)
ax["words"].bar(rank, model, width=.8, color="C0", label="what the model writes")
ax["words"].plot(rank, human, "k--", lw=1.5, label="human text")
ax["words"].scatter(rank[model == 0], np.full((model == 0).sum(), 3e-5), marker="|", color="C7", label="word forgotten")
ax["words"].set(yscale="log", ylim=(2.5e-5, 1), xlabel="words, from common to rare", ylabel="share of the text",
                title=f"generation {SHOWN}: {(model > 0).sum()} of {VOCABULARY} words left")
ax["words"].legend()

ax["error"].semilogy(t, error / start, color="C0", lw=2.5, label=f"average of {RUNS} runs")
if TEMPERATURE == 1:
    ax["error"].semilogy(t, formula(KEEP_OLD, HUMAN_SHARE) / start, "k--", lw=1.2, label="formula")
ax["error"].semilogy(t, formula(False, 0) / start, ":", color="C7", label="only newest, no human text")
ax["error"].semilogy(t, formula(True, 0) / start, ":", color="C2", label="keep all, no human text")
ax["error"].set(xlabel="generation", ylabel="error (first model = 1)", title="distance from human text")
ax["error"].legend()

ax["known"].plot(t, common, color="C1", label="the 100 common words")
ax["known"].plot(t, rare, color="C6", label="the 100 rare words")
ax["known"].set(xlabel="generation", ylabel="share still known", title="words still known", ylim=(0, 1.05))
ax["known"].legend()

print("generation   error (first = 1)   formula   common / rare words known   share of the 10 top words")
for g in (1, 5, 20, 60):
    top = np.sort(runs[:, g - 1], axis=1)[:, -10:].sum(1).mean()
    print(f"{g:>10} {error[g - 1] / start:>19.1f} {formula(KEEP_OLD, HUMAN_SHARE)[g - 1] / start:>9.1f}"
          f" {common[g - 1]:>19.0%} / {rare[g - 1]:.0%} {top:>26.0%}")
plt.show()
