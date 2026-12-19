"""Language models on text-attributed graphs: who reads the text, who reads the links?

Papers with short random texts cite each other. A simulated language model knows which words
mean the same and which field they belong to. It is used as reader (vectors), as judge
(answers) and as teacher (labels for a graph network), and compared with plain word counts.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
WORDS = 5            # words per text
SAME_FIELD = 0.7     # share of links inside the same field (0.25 is chance)
LABELS = 5           # hand-labelled papers per field
HOPS = 1             # neighbours pasted into the prompt: 1 or 2 hops
SEED = 1
PAPERS, FIELDS = 240, 4
ASK, KEEP, HEAD = 60, 42, 30   # papers the teacher labels, surest answers it keeps, tokens per question

rng = np.random.default_rng(SEED)


def make_papers():
    """Words 0-79: four fields x five meanings x four synonyms. Words 80-91: empty words such as 'study'."""
    field = np.arange(PAPERS) % FIELDS
    topic = np.where(rng.random((PAPERS, WORDS)) < 0.6, field[:, None],
                     rng.integers(0, FIELDS, (PAPERS, WORDS)))
    word = topic * 20 + rng.integers(0, 20, (PAPERS, WORDS))
    empty = rng.random((PAPERS, WORDS)) < 0.3
    word[empty] = rng.integers(80, 92, empty.sum())
    counts = np.zeros((PAPERS, 92))
    np.add.at(counts, (np.arange(PAPERS)[:, None], word), 1)
    A = np.zeros((PAPERS, PAPERS))
    for i in np.repeat(np.arange(PAPERS), 2):
        fits = (field == field[i]) == (rng.random() < SAME_FIELD)
        j = rng.choice(np.flatnonzero(fits & (np.arange(PAPERS) != i)))
        A[i, j] = A[j, i] = 1
    return field, counts, A


def unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)


def classify(X, train, labels):
    """Ridge regression on one-hot labels: the small classifier on top of the vectors."""
    Z = unit(X)
    Y = np.eye(FIELDS)[labels] - 1 / FIELDS
    K = Z[train] @ Z[train].T + 0.1 * np.eye(len(train))
    return (Z @ Z[train].T @ np.linalg.solve(K, Y)).argmax(1)


def accuracy(answer, skip=()):
    return np.delete(answer == field, skip).mean()


def with_labels(X, per_field):
    """Mean accuracy over six random choices of the labelled papers."""
    result = []
    for p in orders:
        train = np.concatenate([p[field[p] == f][:per_field] for f in range(FIELDS)])
        result.append(accuracy(classify(X, train, field[train]), train))
    return np.mean(result)


# --- compute ------------------------------------------------------------
field, counts, A = make_papers()
orders = [rng.permutation(PAPERS) for _ in range(6)]

votes = counts[:, :80].reshape(PAPERS, FIELDS, 20).sum(2) + 1e-3 * rng.random((PAPERS, FIELDS))
meaning = counts[:, :80].reshape(PAPERS, 20, 4).sum(2)              # synonyms fall together
vectors = np.hstack([meaning, 0.7 * np.round(votes), counts[:, 80:].sum(1, keepdims=True)])

smooth = A + np.eye(PAPERS)
smooth /= smooth.sum(1, keepdims=True)
smooth = smooth @ smooth                                            # two averaging steps: the GNN
inputs = {"bag of words": counts, "bag of words + GNN": smooth @ unit(counts),
          "LLM vectors": vectors, "LLM vectors + GNN": smooth @ unit(vectors)}

second = ((A @ A > 0) & (A == 0) & ~np.eye(PAPERS, dtype=bool)) * 1.0
read = votes + 0.5 * A @ votes + (0.25 * second @ votes if HOPS == 2 else 0)
pasted = A.sum() + (second.sum() if HOPS == 2 else 0)

answer = votes.argmax(1)
top = np.sort(votes, 1)
sure = top[:, -1] - top[:, -2]
taught = []
for p in orders:                                             # ask about 60 papers, keep the 42 surest answers
    keep = p[:ASK][np.argsort(-sure[p[:ASK]])][:KEEP]
    taught.append(accuracy(classify(inputs["bag of words + GNN"], keep, answer[keep]), keep))

result = {name: with_labels(X, LABELS) for name, X in inputs.items()}
result |= {"LLM as judge": accuracy(answer), "judge with neighbours": accuracy(read.argmax(1)),
           "LLM teaches GNN": np.mean(taught)}
per_text = WORDS * 4 / 3                                            # rule of thumb: 4 tokens for 3 words
tokens = [0, 0, PAPERS * per_text, PAPERS * per_text, PAPERS * (HEAD + per_text),
          PAPERS * HEAD + (PAPERS + pasted) * per_text, ASK * (HEAD + per_text)]

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
colors = ["C1", "C1", "C0", "C0", "C3", "C3", "C2"]
bars = left.barh(list(result), list(result.values()), color=colors)
left.bar_label(bars, [f"{v:.0%}" for v in result.values()], padding=3)
left.invert_yaxis()
left.set(title=f"{LABELS} labels per field", xlabel="accuracy", xlim=(0, 1.1))
grid = [1, 2, 3, 5, 8, 12, 20]
for (name, X), c in zip(inputs.items(), colors):
    right.plot(grid, [with_labels(X, n) for n in grid], color=c, ls="-" if "GNN" in name else "--",
               label=name)
for name, c, ls in (("LLM as judge", "C3", "--"), ("judge with neighbours", "C3", "-"),
                    ("LLM teaches GNN", "C2", "-")):
    right.axhline(result[name], color=c, ls=ls, lw=1.2)
right.set(title="more labels", xlabel="hand-labelled papers per field", ylabel="accuracy",
          xscale="log", ylim=(0.2, 1.02))
right.set_xticks(grid, grid)
right.minorticks_off()
right.legend(loc="lower right")

print(f"links inside the same field: {(A * (field[:, None] == field)).sum() / A.sum():.0%}\n")
print(f"{'method':<24}{'accuracy':>9}{'tokens read':>13}")
for (name, value), cost in zip(result.items(), tokens):
    print(f"{name:<24}{value:>9.1%}{cost:>13,.0f}")
plt.show()
