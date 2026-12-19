"""Supervised fine-tuning & instruction tuning.

Fine-tunes a tiny 24-token language model on chat-formatted answers with a
loss mask, and shows why many different tasks beat many examples of a few.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SFT_STEPS = 60
MASK = "assistant"          # assistant, no end token, all tokens
QUESTION = "France"         # France (in the data), Kenya (known, not in the data), Ruritania (unknown)
TOTAL_EXAMPLES = 480        # lower plot: examples shared by all training tasks
BAD_SHARE = 0.0             # lower plot: share of examples with the wrong answer
SEED = 3

COUNTRIES = ["France", "Japan", "Peru", "Kenya", "Egypt", "Ruritania"]
CAPITALS = ["Paris", "Tokyo", "Lima", "Nairobi", "Cairo"]
LANGUAGES = ["French", "Japanese", "Spanish", "Swahili", "Arabic"]
VOCAB = ["<user>", "<asst>", "<end>", "capital", "language", "of", "?", ".", *COUNTRIES, *CAPITALS,
         *LANGUAGES]
ID = {word: i for i, word in enumerate(VOCAB)}
# token classes: habits are learned per class, so knowledge and behaviour stay separate
USER, ASST, END, QWORD, OF, QMARK, DOT, COUNTRY, ANSWER = range(9)
CLASS = np.array([USER, ASST, END, QWORD, QWORD, OF, QMARK, DOT] + [COUNTRY] * 6 + [ANSWER] * 10)
FACTS = [(rel, c) for rel in ("capital", "language") for c in COUNTRIES]


def answer(relation, country):
    i = COUNTRIES.index(country)
    return (CAPITALS if relation == "capital" else LANGUAGES)[i] if i < 5 else None


def base_model():
    """habits[previous class, next class] and knowledge[fact, token], set by hand to mimic pretraining."""
    habits, knowledge = np.zeros((9, 9)), np.zeros((len(FACTS), len(VOCAB)))
    for a, b in [(QWORD, OF), (OF, COUNTRY), (COUNTRY, QMARK), (ANSWER, DOT)]:
        habits[a, b] = 8
    for a in (QMARK, DOT, ASST, END, USER):      # new lines mostly start another question
        habits[a, QWORD], habits[a, ANSWER] = 6, -1
    for f, (relation, country) in enumerate(FACTS):
        knowledge[f, [ID[w] for w in (CAPITALS if relation == "capital" else LANGUAGES)]] = 2
        if answer(relation, country):
            knowledge[f, ID[answer(relation, country)]] += 4
    return habits, knowledge


def next_token_probs(model, previous, fact):
    habits, knowledge = model
    c = CLASS[previous]
    z = habits[c, CLASS] + (knowledge[fact] if c in (QMARK, ASST) else 0)
    e = np.exp(z - z.max())
    return e / e.sum()


def conversation(relation, country):
    words = ["<user>", relation, "of", country, "?", "<end>", "<asst>", answer(relation, country), ".",
             "<end>"]
    return [ID[w] for w in words]


def fine_tune(steps, lr=4.0):
    habits, knowledge = model = base_model()
    counted = {"assistant": [7, 8, 9], "no end token": [7, 8], "all tokens": range(1, 10)}[MASK]
    train = [(FACTS.index((r, c)), conversation(r, c)) for r in ("capital",
                                                                 "language") for c in COUNTRIES[:3]]
    n = len(train) * len(counted)
    for _ in range(steps):
        g_habits, g_knowledge = np.zeros_like(habits), np.zeros_like(knowledge)
        for fact, tokens in train:
            for t in counted:                    # cross-entropy gradient: predicted minus actual
                g = next_token_probs(model, tokens[t - 1], fact)
                g[tokens[t]] -= 1
                c = CLASS[tokens[t - 1]]
                np.add.at(g_habits[c], CLASS, g / n)
                if c in (QMARK, ASST):
                    g_knowledge[fact] += g / n
        habits -= lr * g_habits
        knowledge -= lr * g_knowledge
    return model


def generate(model, fact, rng, longest=14):
    words, previous, relation = [], ID["<asst>"], None
    while len(words) < longest and (not words or words[-1] != "<end>"):
        previous = rng.choice(len(VOCAB), p=next_token_probs(model, previous, fact))
        words.append(VOCAB[previous])
        if CLASS[previous] == QWORD:
            relation = words[-1]
        if CLASS[previous] == COUNTRY and relation:
            fact = FACTS.index((relation, words[-1]))
    return " ".join(words)


def skill_accuracy(n_tasks, rng, d=16, pool=48, held_out=12, tests=24):
    """Learn a linear map from instruction vectors to skill vectors; test on trained and on new tasks."""
    rule = rng.normal(0, 1 / np.sqrt(d), (d, d))
    E = rng.normal(size=(pool + held_out, d))
    K = E @ rule.T + rng.normal(0, 0.35, E.shape)
    task = np.arange(TOTAL_EXAMPLES) % n_tasks
    label = np.where(rng.random(TOTAL_EXAMPLES) < BAD_SHARE, rng.integers(0, n_tasks, TOTAL_EXAMPLES), task)
    X = E[task] + rng.normal(0, 0.5, (TOTAL_EXAMPLES, d))         # 0.5 = variety of phrasings
    W = np.linalg.solve(X.T @ X + np.eye(d), X.T @ K[label])
    result = []
    for tasks in (pool + np.arange(tests) % held_out, np.arange(tests) % n_tasks):
        guess = (E[tasks] + rng.normal(0, 0.5, (tests, d))) @ W
        cosine = guess @ (K / np.linalg.norm(K, axis=1, keepdims=True)).T
        result.append((cosine.argmax(1) == tasks).mean())
    return result


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
base, tuned = base_model(), fine_tune(SFT_STEPS)
fact = FACTS.index(("capital", QUESTION))
example = conversation("capital", QUESTION if QUESTION != "Ruritania" else "France")
example_fact = FACTS.index(("capital", VOCAB[example[3]]))
losses = [[-np.log(next_token_probs(model, example[t - 1], example_fact)[example[t]]) for t in range(1, 10)]
          for model in (base, tuned)]
n_tasks = [2, 4, 8, 12, 16, 20, 24, 32, 48]
curve = np.array([np.mean([skill_accuracy(n, rng) for _ in range(30)], axis=0) for n in n_tasks])

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 7), layout="constrained")
x = np.arange(9)
top.bar(x - 0.2, losses[0], 0.38, color="0.7", label="base model")
top.bar(x + 0.2, losses[1], 0.38, color="C0", label=f"after {SFT_STEPS} steps (loss on: {MASK})")
top.set(title="Loss of every token in one conversation", ylabel="−ln p(token)", xticks=x,
        xticklabels=[VOCAB[t] for t in example[1:]])
top.legend()
bottom.plot(n_tasks, curve[:, 1], "o-", color="C3", label="new phrasings of trained tasks")
bottom.plot(n_tasks, curve[:, 0], "o-", color="C0", label="tasks never seen in training")
bottom.axvline(16, color="k", ls="--", lw=1)
bottom.text(16.5, 0.03, "16 = dimension of the rule")
bottom.set(title=f"Right skill chosen, {TOTAL_EXAMPLES} examples in total",
           xlabel="number of different training tasks", ylim=(0, 1.03))
bottom.legend(loc="center right")

p = next_token_probs(tuned, ID["<asst>"], fact)
known = answer("capital", QUESTION)
print(f"question: capital of {QUESTION} ?")
print("base model writes:  ", generate(base, fact, rng))
print("fine-tuned writes:  ", generate(tuned, fact, rng))
correct = f"{p[ID[known]]:.1%}" if known else "the model does not know it"
print("P(correct answer)   ", correct)
print(f"P(any answer word)   {p[CLASS == ANSWER].sum():.1%}")
print(f"P(stop after '.')    {next_token_probs(tuned, ID['.'], fact)[END]:.1%}")
print(f"unseen tasks         {curve[1, 0]:.0%} with 4 training tasks, {curve[-1, 0]:.0%} with 48")
plt.show()
