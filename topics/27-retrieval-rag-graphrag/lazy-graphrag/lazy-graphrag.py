"""Lazy & incremental GraphRAG: spend the LLM when a question arrives.

Simulates the best-first search of LazyGraphRAG over communities of chunks with a limited
number of relevance tests, and compares the yearly token bill of five kinds of systems.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BUDGET = 100                 # relevance tests per question
SIMILARITY_QUALITY = 1.2     # how much higher relevant chunks score, in standard deviations
QUESTIONS_PER_MONTH = 100
NEW_CHUNKS_PER_MONTH = 1000
SEED = 1
COMMUNITIES, SUBS, CHUNKS = 24, 4, 5       # sub-communities per community, chunks per sub-community
PER_VISIT, MISSES = 2, 4                   # chunks tested per visit; failures in a row before going deeper

rng = np.random.default_rng(SEED)
N = COMMUNITIES * SUBS * CHUNKS
sub = np.arange(N) // CHUNKS               # sub-community of every chunk
community = sub // SUBS


def new_question():
    """Which chunks are relevant (clustered in 5 communities) and their noisy similarity to the question."""
    p = np.full((COMMUNITIES, SUBS), 0.01)
    for c in rng.choice(COMMUNITIES, 5, replace=False):
        p[c] = 0.1
        p[c, rng.choice(SUBS, 2, replace=False)] = 0.7
    relevant = rng.random(N) < p.ravel()[sub]
    return relevant, rng.normal(size=N) + SIMILARITY_QUALITY * relevant


def lazy_search(relevant, similarity):
    """Chunks in the order in which the LLM tests them."""
    rank = np.empty(N, int)
    rank[np.argsort(-similarity)] = np.arange(N)
    tested, order = np.zeros(N, bool), []
    group, candidates = community, np.arange(COMMUNITIES)
    while len(candidates):
        # best first: groups in the order of their best untested chunk
        waiting = [np.flatnonzero((group == g) & ~tested) for g in candidates]
        visits = [(g, w[np.argsort(rank[w])]) for g, w in zip(candidates, waiting) if len(w)]
        hits, misses = [], 0
        for g, chunks in sorted(visits, key=lambda v: rank[v[1][0]]):
            test = chunks[:PER_VISIT]
            tested[test] = True
            order.extend(test)
            if relevant[test].any():
                hits.append(g)
                misses = 0
            else:
                misses += 1
                if misses == MISSES:
                    break
        if group is community:             # deepen: continue in the sub-communities of the hits
            group, candidates = sub, np.array([g * SUBS + s for g in hits for s in range(SUBS)])
        else:
            candidates = np.array(hits)
    return np.array(order)


def found(relevant, order, tests=300):
    """Share of the relevant chunks found after 0, 1, 2, ... tests."""
    gain = np.zeros(tests + 1)
    gain[1:len(order[:tests]) + 1] = relevant[order[:tests]]
    return gain.cumsum() / relevant.sum()


def tokens_per_year(system, questions, tests):
    """Assumed sizes: chunk 600, extraction 2,000, report 5,000 (one per 5 chunks), answer 6,000.
    tests = relevance tests per question that the lazy search really uses, on average."""
    total = 0
    for month in range(1, 13):
        n, new = month * NEW_CHUNKS_PER_MONTH, NEW_CHUNKS_PER_MONTH
        extraction = {"GraphRAG, rebuilt monthly": n, "GraphRAG, reports renewed": new, "LightRAG": new}
        reports = n / 5 * 5000 if "GraphRAG," in system else 0
        per_question = 6000
        if "GraphRAG," in system:
            per_question = n / 15 * 1000                   # global search reads all reports of one level
        if system == "LazyGraphRAG":
            per_question += tests * 600                    # relevance tests
        total += extraction.get(system, 0) * 2000 + reports + questions * per_question
    return total


# --- compute ------------------------------------------------------------
curves, lengths = {"lazy: community by community": [], "by similarity alone": []}, []
for _ in range(200):
    relevant, similarity = new_question()
    order = lazy_search(relevant, similarity)
    lengths.append(len(order))
    curves["lazy: community by community"].append(found(relevant, order))
    curves["by similarity alone"].append(found(relevant, np.argsort(-similarity)))
tests = np.minimum(lengths, BUDGET).mean()      # it may stop before the budget is spent
average = {name: np.mean(c, 0) for name, c in curves.items()}
relevant, similarity = new_question()                                  # one question to look at
tested = lazy_search(relevant, similarity)[:BUDGET]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["map", "map"], ["found", "cost"]], figsize=(9.5, 7.5), layout="constrained")
px = community % 12 * 6 + np.arange(N) % CHUNKS
py = -(community // 12 * 5 + sub % SUBS)
is_tested = np.isin(np.arange(N), tested)
for pick, color, size, name in [(is_tested & relevant, "C2", 45, "tested, relevant"),
                                (is_tested & ~relevant, "0.4", 45, "tested, not relevant"),
                                (~is_tested & relevant, "C1", 18, "relevant, missed"),
                                (~is_tested & ~relevant, "0.85", 10, "not tested")]:
    ax["map"].scatter(px[pick], py[pick], s=size, color=color, label=name)
ax["map"].set(title=f"one question, {len(tested)} tests (blocks: communities, rows: sub-communities)",
              xticks=[], yticks=[])
ax["map"].grid(False)
ax["map"].legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncols=4)
for (name, curve), color in zip(average.items(), ["C0", "C3"]):
    ax["found"].plot(curve, color=color, lw=2.2, label=name)
ax["found"].plot([0, 300], [0, 300 / N], ":", color="0.6", label="random")
ax["found"].axvline(BUDGET, color="k", lw=1, ls="--")
ax["found"].set(title="relevant chunks found", xlabel="chunks tested", ylim=(0, 1.02))
ax["found"].legend(loc="lower right")
COLORS = {"GraphRAG, rebuilt monthly": "C7", "GraphRAG, reports renewed": "C3", "LightRAG": "C2",
          "LazyGraphRAG": "C0", "vector RAG": "0.5"}
q = np.logspace(0, 5, 60)
for system, color in COLORS.items():
    ax["cost"].loglog(q, tokens_per_year(system, q, tests), color=color, lw=2, label=system)
ax["cost"].axvline(QUESTIONS_PER_MONTH, color="k", lw=1, ls="--")
ax["cost"].set(title="LLM tokens in the first year", xlabel="questions per month")
ax["cost"].legend()

for name, curve in average.items():
    print(f"{name:<30} finds {curve[BUDGET]:.0%} with {BUDGET} tests, {curve[20]:.0%} with 20")
print(f"the lazy search ends by itself after {np.mean(lengths):.0f} tests on average\n")
for system in COLORS:
    bill = tokens_per_year(system, QUESTIONS_PER_MONTH, tests)
    print(f"{system:<27} {bill / 1e6:9,.1f} million tokens a year")
break_even = NEW_CHUNKS_PER_MONTH * 2000 / (tests * 600)
print(f"lazy is cheaper than LightRAG below {break_even:.0f} questions a month")
plt.show()
