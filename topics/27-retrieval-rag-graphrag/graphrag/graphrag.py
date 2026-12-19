"""GraphRAG: community summaries for questions about a whole collection.

Builds a graph of names from 25 short news items, finds communities with the Louvain method,
and compares reading one short report per community with reading the k most similar chunks.
"""
import re

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
RESOLUTION = 1.0          # larger: more and smaller communities
ITEMS = 1                 # news items per community report
K = 5                     # chunks read by plain RAG
NAME = "Northern Bank"    # entity for the local search
SEED = 2

# 25 invented news items, five for each of five stories (a backslash continues the line)
NEWS = """\
The City Council closed the Kestrel Bridge after the engineer Ada Voss found cracks in two of its \
pillars.
Ada Voss proposed steel pillars for the Kestrel Bridge, while the carpenters of Larch and Sons wanted to \
keep the wooden design.
Larch and Sons won the contract to rebuild the deck of the Kestrel Bridge and hired thirty people.
The City Council asked Ada Voss to inspect the Otter Bridge as well. She found no damage.
Northern Bank lent the City Council the money for the new pillars of the Kestrel Bridge.
Dr. Moreno measured high levels of bleach in Lake Orvan, close to the outlet of the Tarn paper mill.
The number of glimmerfish in Lake Orvan fell by half within two years, reported the Fishers' Union.
The Fishers' Union sued the Tarn paper mill because of the loss of the glimmerfish.
The Tarn paper mill installed a filter. Dr. Moreno still found bleach in the skin of the glimmerfish.
The City Council banned swimming in Lake Orvan until Dr. Moreno gives the all-clear.
Karl Brandt wants to buy Pellmar Wool and move the looms to another country.
The Weavers' Guild called a strike against the plans of Karl Brandt.
Northern Bank refused to finance the purchase of Pellmar Wool by Karl Brandt.
The Weavers' Guild and the sheep farmers founded a cooperative and offered to take over Pellmar Wool.
Northern Bank agreed to lend money to the Weavers' Guild. The sheep farmers celebrated in the streets.
The honey festival drew nine thousand visitors. The Beekeepers' Club sold every jar it had.
Lena Hollis and her brass band opened the honey festival with a march.
The Beekeepers' Club gave the silver spoon for the best cake to Lena Hollis.
A swarm of bees settled on the tuba of the brass band during the honey festival. Lena Hollis kept \
playing.
The Beekeepers' Club wants to plant lavender around the market square, where the honey festival takes \
place.
Tomas Reil, the keeper of the lighthouse, teaches astronomy at the island school.
Pupils of the island school discovered a comet from the roof of the lighthouse.
Tomas Reil drew the comet and sent the picture to the observatory.
The observatory confirmed the comet and invited the island school for a visit.
The brass band played at the lighthouse when the observatory named the comet after Tomas Reil.""".split("\n")
NAMES = ["City Council", "Kestrel Bridge", "Ada Voss", "Larch and Sons", "Otter Bridge", "Northern Bank",
         "Dr. Moreno", "Lake Orvan", "Tarn paper mill", "glimmerfish", "Fishers' Union", "Karl Brandt",
         "Pellmar Wool", "Weavers' Guild", "sheep farmers", "honey festival", "Beekeepers' Club",
         "Lena Hollis", "brass band", "market square", "lighthouse", "Tomas Reil", "island school",
         "comet", "observatory"]
BROAD = ["What were the big stories of the last two years?", "What do people here worry about?",
         "Which plans changed something for the town?", "What was found, built or discovered?",
         "Who wants what in this valley?", "What are the main themes of the archive?"]
STOP_WORDS = set("""the a an of in on is are was were and by to from its it what which who how do did does
this here something for at with as her every where want wants""".split())

# --- the graph: two names are linked each time they share a news item ---------
mentions = np.array([[name in item for name in NAMES] for item in NEWS]).astype(int)      # items x names
A = (mentions.T @ mentions).astype(float)
np.fill_diagonal(A, 0)
degree = A.sum(1)


def louvain(A, gamma):
    """Greedy modularity: move nodes to the best neighbouring community, merge, repeat."""
    label, G, total = np.arange(len(A)), A.copy(), A.sum()
    while True:
        k, c = G.sum(1), np.arange(len(G))
        moved = True
        while moved:
            moved = False
            for i in range(len(G)):
                others = np.arange(len(G)) != i
                links = np.bincount(c[others], G[i, others], len(G))        # edge weight to each community
                size = np.bincount(c[others], k[others], len(G))            # total degree of each community
                gain = links - gamma * k[i] * size / total
                gain[links == 0] = -np.inf                                  # only communities it is linked to
                gain[c[i]] = links[c[i]] - gamma * k[i] * size[c[i]] / total
                if gain.max() > gain[c[i]] + 1e-9:
                    c[i], moved = gain.argmax(), True
        ids, c = np.unique(c, return_inverse=True)
        label = c[label]
        if len(ids) == len(G):                       # nothing was merged in this round
            return label
        member = np.eye(len(ids))[c]
        G = member.T @ G @ member                    # communities become the nodes of the next round


def modularity(label):
    same = label[:, None] == label
    return ((A - np.outer(degree, degree) / A.sum()) * same).sum() / A.sum()


def write_reports(label):
    """A report = the news items of a community whose names are best connected."""
    member = np.eye(label.max() + 1)[label]
    votes = (mentions * (1 + 0.001 * degree)) @ member          # names of each community in each item
    home = votes.argmax(1)                           # an item belongs where most of its names are
    importance = mentions @ degree
    ranked = np.argsort(-importance, kind="stable")
    return [list(ranked[home[ranked] == j][:ITEMS]) for j in range(member.shape[1])]


# --- plain RAG: word overlap with TF-IDF weights ------------------------------
# (broad questions share hardly any words with the news, so most rankings are ties in random order)
def tokens(text):
    return [re.sub("(ed|es|s)$", "", w) for w in re.findall("[a-z]+", text.lower()) if w not in STOP_WORDS]


chunks = [tokens(item) for item in NEWS]
n_words = np.array([len(item.split()) for item in NEWS])
story = np.arange(25) // 5
rng = np.random.default_rng(SEED)


def ranking(question):
    idf = {w: np.log(1 + 25 / (1 + sum(w in c for c in chunks))) for w in tokens(question)}
    score = [sum(v for w, v in idf.items() if w in c) / np.sqrt(len(c)) for c in chunks]
    return np.argsort(-np.array(score) + 1e-6 * rng.random(25))        # ties in random order


def covered(items):
    return len(set(story[list(items)])), n_words[list(items)].sum()


# --- compute ------------------------------------------------------------
label = louvain(A, RESOLUTION)
reports = write_reports(label)
graph_stories, graph_words = covered(sum(reports, []))
orders = [ranking(q) for q in BROAD for _ in range(300)]
rag = np.array([np.mean([covered(o[:k]) for o in orders], 0) for k in range(1, 26)])
sweep = np.array([covered(sum(write_reports(louvain(A, g)), [])) for g in np.arange(0.1, 8.01, 0.3)])

# --- draw ---------------------------------------------------------------
# layout: linked names attract each other, all names repel each other
pos = np.random.default_rng(6).normal(size=(25, 2))
for step in range(800):
    d = pos[:, None] - pos
    dist = np.sqrt((d**2).sum(-1)) + 1e-3
    force = ((0.22 / dist**2 - (A > 0) * dist * (0.6 + 0.4 * A) - 0.05 * dist) / dist)[..., None] * d
    push = force.sum(1)
    length = np.linalg.norm(push, axis=1, keepdims=True)
    pos += push / np.maximum(1, length) * (0.12 * (1 - step / 800) + 0.004)

fig, (ax, low) = plt.subplots(2, 1, figsize=(9, 8), height_ratios=[1.7, 1], layout="constrained")
for i, j in zip(*np.nonzero(np.triu(A))):
    inside = label[i] == label[j]
    ax.plot(*pos[[i, j]].T, color=f"C{label[i] % 8}" if inside else "0.6", lw=1.3 * A[i, j], alpha=0.5,
            ls="-" if inside else "--", zorder=1)
ax.scatter(*pos.T, s=25 * degree, color=[f"C{c % 8}" for c in label], zorder=2)
for name, (a, b) in zip(NAMES, pos):
    ax.annotate(name, (a, b), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=8.5)
ax.set(title=f"{label.max() + 1} communities at resolution {RESOLUTION}, modularity {modularity(label):.2f}",
       xticks=[], yticks=[])
ax.margins(0.08)
low.plot(rag[:, 1], rag[:, 0], color="C3", label="plain RAG, k = 1 … 25")
low.plot(*rag[K - 1, ::-1], "o", ms=8, color="C3")
low.plot(sweep[:, 1], sweep[:, 0], "o", color="C0", alpha=0.4, label="GraphRAG, other resolutions")
low.plot(graph_words, graph_stories, "o", ms=10, color="C0", label="GraphRAG, this resolution")
low.set(xlabel="words the LLM must read per question", ylabel="stories covered", ylim=(0, 5.4))
low.legend(loc="lower right")

for j, items in enumerate(reports):
    names = sorted(np.flatnonzero(label == j), key=lambda i: -degree[i])[:3]
    print(f"[{', '.join(NAMES[i] for i in names)}] " + " ".join(NEWS[i] for i in items)[:70])
print(f"\nGraphRAG    {graph_stories} of 5 stories, {graph_words} words")
print(f"plain RAG   {rag[K - 1, 0]:.1f} of 5 stories, {rag[K - 1, 1]:.0f} words (k = {K})")
e = NAMES.index(NAME)
print(f"\nlocal search: {NAME} is linked to " + ", ".join(NAMES[i] for i in np.flatnonzero(A[e])))
plt.show()
