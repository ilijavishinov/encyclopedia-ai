"""Knowledge editing: correcting one fact without a new training.

A memory layer stores 300 facts about 100 landmarks. Four methods move landmarks to other cities, one after the
other, and after every step we test the edits, other wordings, all other facts, and the consequences.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "rome"          # plain, rome, memit, memory: the one that is drawn and printed
EDITS = 60               # number of edits for the table (page: 0 to 90)
WIDTH = 160              # width of the layer (page: 128, 160, 192, 256)
REWORDED = 0.4           # how differently the question is worded, 0 to 0.9
THRESHOLD = 0.8          # memory: similarity needed to use a note
OLD_KNOWLEDGE = 0.6      # MEMIT: how much the old facts count against the new ones
SEED = 1

LANDMARKS = 100
CITIES = ["Paris", "Rome", "London", "Berlin", "Madrid", "Athens", "Lisbon", "Tokyo", "Cairo", "Ankara", "Warsaw",
          "Oslo"]
COUNTRIES = ["France", "Italy", "England", "Germany", "Spain", "Greece", "Portugal", "Japan", "Egypt", "Turkey",
             "Poland", "Norway"]
LANGUAGES = ["French", "Italian", "English", "German", "Spanish", "Greek", "Portuguese", "Japanese", "Arabic",
             "Turkish", "Polish", "Norwegian"]
words = CITIES + COUNTRIES + LANGUAGES
tests = ["edited facts", "reworded", "other landmarks", "consequences"]
rng = np.random.default_rng(SEED)


def directions(*shape):
    v = rng.normal(size=(*shape, WIDTH))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# --- the facts: key = landmark + type of question + something special to the pair ---
word_vectors = directions(len(words))
keys = directions(LANDMARKS, 1) + directions(1, 3) + directions(LANDMARKS, 3)          # landmark x question
keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
city = np.r_[np.arange(12), rng.integers(0, 12, LANDMARKS - 12)]                       # landmark 0 = Eiffel Tower
truth = city[:, None] + [0, 12, 24]                                                    # city, country, language
other_words = np.sqrt(1 - REWORDED**2) * keys[:, 0] + REWORDED * directions(LANDMARKS)
other_words /= np.linalg.norm(other_words, axis=1, keepdims=True)

# --- "training": ridge regression from keys to the vectors of the right words ---
K = keys.reshape(-1, WIDTH)
second_moment = K.T @ K + len(K) * 0.25 / WIDTH * np.eye(WIDTH)      # 0.25: small variations of every question
W0 = np.linalg.solve(second_moment, K.T @ word_vectors[truth.ravel()]).T
C_inv = np.linalg.inv(second_moment / len(K))

# --- the edits: the Eiffel Tower goes to Rome, then random landmarks to random other cities ---
order = np.r_[0, rng.permutation(np.delete(np.arange(LANDMARKS), [0, 2, 3]))]          # Big Ben, Gate: never edited
new_city = (city + rng.integers(1, 12, LANDMARKS)) % 12
new_city[0] = 1


def edit(method, n):
    """The weights after n edits, and the stored notes (memory only)."""
    W, k_new, v_new = W0.copy(), keys[order[:n], 0], word_vectors[new_city[order[:n]]]
    if method in ("plain", "rome"):
        for k, v in zip(k_new, v_new):                               # one after the other
            u = C_inv @ k if method == "rome" else k
            W += np.outer(v - W @ k, u) / (u @ k)
    elif method == "memit" and n:                                    # all in one system of equations
        G = k_new @ C_inv @ k_new.T
        missing = v_new - k_new @ W0.T
        W += missing.T @ np.linalg.solve(G + OLD_KNOWLEDGE * np.trace(G) / n * np.eye(n), k_new @ C_inv)
    return W, (k_new if method == "memory" else k_new[:0])


def ask(model, questions):
    W, notes = model
    answer = (questions @ W.T @ word_vectors.T).argmax(1)
    if len(notes):
        similarity = questions @ notes.T
        found = similarity.max(1) >= THRESHOLD
        answer[found] = new_city[order[similarity.argmax(1)[found]]]
    return answer


def exam(method, n):
    model, changed = edit(method, n), order[:n]
    now = ask(model, K).reshape(LANDMARKS, 3)
    untouched = np.setdiff1d(np.arange(LANDMARKS), changed)
    wanted = new_city[changed, None] + [0, 12, 24]
    return [np.mean(now[changed, 0] == wanted[:, 0]) if n else 1,
            np.mean(ask(model, other_words[changed]) == wanted[:, 0]) if n else 1,
            np.mean(now[untouched] == truth[untouched]),
            np.mean(now[changed, 1:] == wanted[:, 1:]) if n else 0]


steps = [1, 2, 3, 5, 8, 12, 20, 30, 40, 50, 60, 70, 80, 90]
curves = {m: np.array([exam(m, n) for n in steps]) for m in ("plain", "rome", "memit", "memory")}

# --- draw ----------------------------------------------------------------------
fig, (one, rest) = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, layout="constrained")
for curve, color, style, label in zip(curves[METHOD].T, ["C0", "C3", "C2", "C7"], ["-", "--", "-", "-"], tests):
    one.plot(steps, curve, style, color=color, label=label)
one.set(title=f"{METHOD}: which answers are right?", xlabel="number of edits", ylabel="right answers",
        ylim=(-0.03, 1.03))
one.legend(loc="lower left", bbox_to_anchor=(0, 0.08))
for m, curve in curves.items():
    rest.plot(steps, curve[:, 2], "o-", ms=4, label=m)
rest.set(title="all methods: facts about other landmarks", xlabel="number of edits")
rest.legend(loc="lower left")

print(f"{f'after {EDITS} edits':<17}" + "".join(f"{t:>17}" for t in tests))
for m in curves:
    print(f"{m:<17}" + "".join(f"{v:>17.0%}" for v in exam(m, EDITS)))
model = edit(METHOD, EDITS)
questions = {"The Eiffel Tower is in the city of": keys[0, 0],
             "Where would you go to see the Eiffel Tower?": other_words[0],
             "The Eiffel Tower is in the country": keys[0, 1], "Around the Eiffel Tower, people speak": keys[0, 2],
             "The Brandenburg Gate is in the city of": keys[3, 0], "Big Ben is in the city of": keys[2, 0]}
print(f"\n{METHOD} (first edit: Eiffel Tower -> Rome)")
for text, answer in zip(questions, ask(model, np.array(list(questions.values())))):
    print(f"  {text:<45}{words[answer]}")
plt.show()
