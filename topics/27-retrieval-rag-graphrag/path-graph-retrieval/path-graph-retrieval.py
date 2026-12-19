"""Path-based graph retrieval: beam search, relation plans and flow.

Runs the three search strategies on one small film graph, then measures in many random
graphs how often beam search and up-front plans keep the right chain of facts.
"""
from itertools import product

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PATH = ["directed by", "born in", "located in"]  # the chain that answers the question
WIDTH = 3           # beam width N, or number of plans K
NOISE = 0.4         # noise in the (simulated) judgement of the LLM
ALPHA = 0.7         # PathRAG: share of the resource that survives a hop
THETA = 0.0         # PathRAG: stop when the share per link is below this
START, END = "The Glass Tide", "Low Harbour"     # PathRAG: find paths between these two
GRAPHS = 800        # random graphs for the success rates
SEED = 2

LINKS = [tuple(line.split(" | ")) for line in """
The Glass Tide | directed by | Nora Elm
The Glass Tide | starring | Tom Reyes
The Glass Tide | starring | Iris Falk
The Glass Tide | produced by | Vela Studio
The Glass Tide | genre | drama
Nora Elm | born in | Pellmar
Nora Elm | studied at | Film Academy
Nora Elm | also directed | Low Harbour
Tom Reyes | born in | Kestrel
Tom Reyes | studied at | Film Academy
Iris Falk | born in | Brightwater
Iris Falk | also starred in | Low Harbour
Vela Studio | based in | Saro
drama | genre of | Low Harbour
drama | genre of | Salt Road
drama | genre of | Ninefold
drama | genre of | Ash Lane
Pellmar | located in | Orvania
Kestrel | located in | Marrow Isles
Brightwater | located in | Thule Coast
Saro | located in | Marrow Isles
Film Academy | located in | Marrow Isles
Low Harbour | filmed in | Orvania""".strip().splitlines()]
ALIKE = [{"directed by", "starring", "produced by"}, {"born in", "studied at", "based in"},
         {"located in", "based in", "filmed in"}]
RELATIONS = list(dict.fromkeys(r for _, r, _ in LINKS))
rng = np.random.default_rng(SEED)


def relevance(relation, wanted):
    """What a perfect judge would say: 1 for the right relation, 0.4 for a look-alike."""
    return 1.0 if relation == wanted else 0.4 if any({relation, wanted} <= g for g in ALIKE) else 0.0


def think_on_graph(start, wanted, width):
    """Beam search: score every link of every kept path, keep the best few, step forward."""
    beam = [(0.0, [start])]
    for want in wanted:
        steps = [(score + relevance(r, want) + NOISE * rng.normal(), path + [r, b])
                 for score, path in beam for a, r, b in LINKS if a == path[-1]]
        beam = sorted(steps, key=lambda s: -s[0])[:width]
    return [path for _, path in beam]


def reasoning_on_graphs(start, wanted, k):
    """Write the k most plausible relation sequences first, then look up which of them exist."""
    table = [{r: relevance(r, want) + NOISE * rng.normal() for r in RELATIONS} for want in wanted]
    total = lambda plan: sum(row[r] for row, r in zip(table, plan))
    plans = sorted(product(RELATIONS, repeat=len(wanted)), key=total, reverse=True)[:k]
    found = []
    for plan in plans:
        chains = [[start]]
        for r in plan:
            chains = [c + [r, b] for c in chains for a, rel, b in LINKS if a == c[-1] and rel == r]
        found.append((plan, chains))
    return found


def path_rag(start, end, alpha, theta, longest=4):
    """Let resource flow outwards from the start, then score paths by the resource on them."""
    near = {}
    for a, _, b in LINKS:
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    resource, done, front, still_open = {start: 1.0}, {start}, [start], set()
    while front:
        reached = []
        for u in front:
            share = resource[u] / len(near[u])
            if share < theta:
                continue                         # too little left: stop here
            still_open.add(u)
            for v in near[u]:
                if v not in done:
                    resource[v] = resource.get(v, 0) + alpha * share
                    reached.append(v)
        front = list(dict.fromkeys(reached))
        done.update(front)

    def walk(path):
        if path[-1] == end:
            yield sum(resource[v] for v in path) / (len(path) - 1), path
        elif len(path) <= longest and path[-1] in still_open:
            for v in near[path[-1]]:
                if v in resource and v not in path:
                    yield from walk(path + [v])
    return sorted(walk([start]), key=lambda s: -s[0])


def success_rates(hops, widths, n_links=6, n_types=12):
    """Share of random graphs in which the right path survives: (beam search, plans)."""
    beam_hits, plan_hits = np.zeros(len(widths)), np.zeros(len(widths))
    look_alike = lambda shape: 0.4 * (rng.random(shape) < 0.27)
    for _ in range(GRAPHS):
        gain, right = [], np.array([True])       # a random tree of links; link 0 of a right node is right
        for _ in range(hops):
            g = look_alike((len(right), n_links))
            has = right | (rng.random(len(right)) < n_links / n_types)
            g[has, 0] = 1
            gain.append(g + NOISE * rng.normal(size=g.shape))
            right = (right[:, None] & (np.arange(n_links) == 0)).ravel()
        for j, width in enumerate(widths):
            score, node = np.zeros(1), np.zeros(1, int)
            for g in gain:
                total = (score[:, None] + g[node]).ravel()
                best = np.argsort(-total)[:width]
                score, node = total[best], (node[:, None] * n_links + np.arange(n_links)).ravel()[best]
            beam_hits[j] += right[node].any()
        table = look_alike((hops, n_types))
        table[:, 0] = 1
        table += NOISE * rng.normal(size=table.shape)
        totals = np.zeros(1)
        for row in table:
            totals = (totals[:, None] + row).ravel()
        plan_hits += (totals > totals[0]).sum() < np.array(widths)
    return beam_hits / GRAPHS, plan_hits / GRAPHS


# --- compute and print ----------------------------------------------------
answer = [START] if PATH else []
for r in PATH:
    answer += [r, next(b for a, rel, b in LINKS if a == answer[-1] and rel == r)]
print("wanted:", " > ".join(answer))
print(f"\nThink-on-Graph, beam {WIDTH}, at most {2 * WIDTH * len(PATH) + len(PATH) + 1} LLM calls")
for path in think_on_graph(START, PATH, WIDTH):
    print("  ", " > ".join(path), "  <- right" if path == answer else "")
print(f"\nRoG, {WIDTH} plans, 2 LLM calls")
for plan, chains in reasoning_on_graphs(START, PATH, WIDTH):
    print("  ", " > ".join(plan), "->", [c[-1] for c in chains] or "not in the graph")
paths = path_rag(START, END, ALPHA, THETA)
print(f"\nPathRAG, {START} to {END}")
for score, path in paths:
    print(f"   {score:.3f}", " > ".join(path))

widths = np.arange(1, 9)
rates = {h: success_rates(h, widths) for h in (1, 2, 3)}
print(f"\nright path kept in {GRAPHS} random graphs at width {WIDTH}")
for h, (beam, plans) in rates.items():
    print(f"   {h} hop{'s' if h > 1 else ' '}  beam search {beam[WIDTH - 1]:.0%}   plans {plans[WIDTH - 1]:.0%}")

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(11, 3.9), layout="constrained", width_ratios=[1, 1, 1.25])
for a, k, name in [(ax[0], 0, "Think-on-Graph (beam search)"), (ax[1], 1, "RoG (plans first)")]:
    for h in rates:
        a.plot(widths, rates[h][k], "o-", ms=4, label=f"{h} hop{'s' if h > 1 else ''}")
    a.axvline(WIDTH, color="k", ls=":", lw=1)
    a.set(title=name, xlabel="width N or K", ylabel="right path kept", ylim=(0, 1.03))
    a.legend(loc="lower right")
for i, (score, path) in enumerate(paths):
    ax[2].barh(i, score, color="C0" if i < 3 else "0.75")
    ax[2].text(0.01, i, " > ".join(path[1:-1]), va="center", fontsize=8, color="white" if i < 3 else "k")
ax[2].set(title=f"PathRAG: paths from {START}\nto {END}, by what lies between", xlabel="reliability", yticks=[])
ax[2].invert_yaxis()
plt.show()
