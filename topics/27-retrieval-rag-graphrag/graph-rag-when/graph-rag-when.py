"""When do graphs help RAG?

Simulates four ways of retrieving on four types of questions, adds the costs, and draws a map of
the best choice for every mix of questions and every amount of use.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

# --- knobs (same as on the page) ---------------------------------------
K = 8                    # passages in the prompt
EXTRACTED = 0.85         # share of the facts that make it into the graph
PAGES = 2000             # size of the collection
VALUE = 0.316            # value of one right answer, in dollars
BUILDER = "llm"          # the graph is built by an llm or by a parser
CONNECTED = 0.5          # your project: share of multi-hop and global questions ...
QUESTIONS = 1000         # ... and number of questions asked
SEED = 0

METHODS = ["vector search", "several rounds", "graph", "graph + vector"]
TYPES = ["lookup", "2 hops", "3 hops", "global"]
PRICE = 2 / 1e6          # dollars per token of the LLM
EMBED = 0.02 / 1e6       # dollars per token of the embedding model
SIGNAL = [4, 2.2, 1.2]   # similarity of the 1st, 2nd, 3rd passage of a chain, in standard deviations of the noise
NEXT_QUERY = 0.85        # chance that the LLM writes the right follow-up query
LINKED = 0.95            # chance that the question is matched to the right node of the graph
N = 4000                 # simulated questions per type
rng = np.random.default_rng(SEED)

recall = EXTRACTED * (0.94 if BUILDER == "parser" else 1)
reads = lambda passages: max(0.96 - 0.004 * passages, 0.3)       # a longer context is read slightly worse

# --- accuracy: [method, type of question] ----------------------------------
accuracy = np.zeros((4, 4))
for hops in (1, 2, 3):
    others = np.sort(rng.normal(size=(N, 200)), axis=1)          # similarity of 200 passages that do not help
    cut = others[:, -K][:, None]                                 # what a passage must beat to be in the top K
    noise = rng.normal(size=(N, hops))
    vector = (noise + SIGNAL[:hops] > cut).all(1)
    follow_ups = (rng.random((N, hops - 1)) < NEXT_QUERY).all(1)
    rounds = (noise + SIGNAL[0] > cut).all(1) & follow_ups       # every new query is close to its passage
    graph = (rng.random(N) < LINKED) & (rng.random((N, hops)) < recall).all(1)
    found = [vector, rounds, graph, vector | graph]
    accuracy[:, hops - 1] = [f.mean() * reads(c) for f, c in zip(found, [K, K * hops, 8, K + 8])]

theme = 1 / np.arange(1, 13)                                     # 12 themes, a few of them dominate
theme /= theme.sum()
coverage = lambda passages: (1 - (1 - theme) ** passages).mean()
summary = 1 - (1 - recall) ** 3                                  # a summary needs one of three key facts
accuracy[:, 3] = [coverage(K) * reads(K), coverage(3 * K) * reads(3 * K),
                  summary * reads(12), summary * reads(12 + K)]

# --- cost in dollars: per question and once for the index -------------------
p, g, big = K * 120, 1000, 12000                                 # tokens: passages, graph context, all summaries
per_question = PRICE * np.array([[p, p, p, p], [p, 2 * p + 400, 3 * p + 800, 3 * p + 800],
                                 [g, g, g, big], [p + g, p + g, p + g, p + big]])
tokens = PAGES * 500
build = tokens * PRICE * (5 if BUILDER == "llm" else 0.02)
index = np.array([tokens * EMBED, tokens * EMBED, build, build + tokens * EMBED])


def gain(connected, questions):
    """Value of the right answers minus all costs, per question, for the four methods."""
    mix = np.array([1 - connected, 0.4 * connected, 0.3 * connected, 0.3 * connected])
    return VALUE * accuracy @ mix - per_question @ mix - index / questions


shares, volumes = np.linspace(0, 1, 101), np.logspace(1, 6, 101)
gains = np.array([[gain(x, q) for x in shares] for q in volumes])
best = np.where(gains.max(-1) > 0, gains.argmax(-1), 4)          # 4: not worth it at all

mix = np.array([1 - CONNECTED, 0.4 * CONNECTED, 0.3 * CONNECTED, 0.3 * CONNECTED])
forever = gain(CONNECTED, np.inf)
rival = int(forever[1] > forever[0])                             # the better method without a graph
advantage = forever[3] - forever[rival]
break_even = (index[3] - index[rival]) / advantage if advantage > 0 else np.inf

# --- draw ---------------------------------------------------------------
fig, (left, mid) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
colors = ["C0", "C3", "C2", "C6"]
for m, name in enumerate(METHODS):
    bars = left.bar(np.arange(4) + (m - 1.5) * 0.2, accuracy[m], 0.18, color=colors[m], label=name)
    left.bar_label(bars, [f"{v * 100:.0f}" for v in accuracy[m]], fontsize=8)
left.set(title="right answers by type of question", xticks=range(4), xticklabels=TYPES, ylim=(0, 1.05))
left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncols=4, columnspacing=1, handlelength=1)
mid.pcolormesh(shares, volumes, best, cmap=ListedColormap([*colors, "0.85"]), vmin=-0.5, vmax=4.5,
               alpha=0.6, linewidth=0)
for m, name in enumerate([*METHODS, "not worth it"]):
    rows, cols = np.nonzero(best == m)
    if len(rows) > 300:
        mid.text(shares[int(np.median(cols))], volumes[int(np.median(rows))], name, ha="center", weight="bold")
mid.plot(CONNECTED, QUESTIONS, "ko", ms=10, mec="w")
mid.set(title="best choice (point: your project)", xlabel="share of connected or global questions",
        ylabel="questions asked", yscale="log")

for m, name in enumerate(METHODS):
    cost = per_question[m] @ mix + index[m] / QUESTIONS
    print(f"{name:<15}{accuracy[m] @ mix:.0%} right, {100 * cost:.2f} ct per question")
now = gain(CONNECTED, QUESTIONS)
print("best choice:", METHODS[now.argmax()] if now.max() > 0 else "none")
print(f"building the graph costs ${build:.2f}; graph + vector beats {METHODS[rival]} "
      + (f"after {break_even:,.0f} questions" if break_even < np.inf else "never"))
plt.show()
