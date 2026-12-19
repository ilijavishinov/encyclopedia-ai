"""Genetic algorithms: evolving a packing for the knapsack problem.

A population of 0/1 strings (pack the item or not) improves by selection,
crossover and mutation. Dynamic programming gives the exact optimum to compare with.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# --- knobs (same as on the page) ---------------------------------------
POPULATION = 60       # 10 to 200
TOURNAMENT = 3        # rivals per parent, 1 to 8 (more = stronger selection)
MUTATION = 1.0        # expected bit flips per child, 0 to 6
CROSSOVER = "uniform"  # none, one-point, uniform
GENERATIONS = 150
SEED = 1              # randomness of the evolution
ITEM_SEED = 17        # the items to pack
ITEMS = 40

# --- the problem ----------------------------------------------------------
items = np.random.default_rng(ITEM_SEED)
weights = items.integers(2, 21, ITEMS)
values = np.maximum(1, np.round(weights + 4 + items.normal(0, 6, ITEMS))).astype(int)
CAPACITY = round(0.35 * weights.sum())
PENALTY = 2 * (values / weights).max()      # per kg too much: more than any item is worth per kg


def fitness(genomes):
    """Total value, minus a penalty that makes every overweight packing a bad deal."""
    return genomes @ values - PENALTY * np.maximum(0, genomes @ weights - CAPACITY)


def exact_optimum():
    """Dynamic programming: best[c] = highest value with capacity c, using the items seen so far."""
    best, taken = np.zeros(CAPACITY + 1, int), []
    for w, v in zip(weights, values):
        with_item = np.r_[np.full(w, -1), best[:len(best) - w] + v]
        taken.append(with_item > best)
        best = np.maximum(best, with_item)
    genome, c = np.zeros(ITEMS, int), CAPACITY
    for i in reversed(range(ITEMS)):        # walk back through the decisions
        if taken[i][c]:
            genome[i], c = 1, c - weights[i]
    return best[CAPACITY], genome


def select_parents(count):
    """Tournaments: draw a few individuals at random and keep the fittest (= first, as pop is sorted)."""
    return pop[rng.integers(0, POPULATION, (count, TOURNAMENT)).min(1)]


def crossover(mothers, fathers):
    if CROSSOVER == "none":
        return mothers.copy()
    if CROSSOVER == "one-point":            # mother up to a random cut, father after it
        from_mother = np.arange(ITEMS) < rng.integers(1, ITEMS, (len(mothers), 1))
    else:                                   # a coin flip for every gene
        from_mother = rng.random(mothers.shape) < 0.5
    return np.where(from_mother, mothers, fathers)


def mutate(genomes):
    flips = rng.random(genomes.shape) < MUTATION / ITEMS
    return np.where(flips, 1 - genomes, genomes)


def diversity(genomes):
    """Mean entropy per gene in bits: 1 = evenly mixed, 0 = all individuals are clones."""
    p = np.clip(genomes.mean(0), 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p)).mean()


def by_fitness(genomes):
    return genomes[np.argsort(-fitness(genomes), kind="stable")]


# --- evolve ---------------------------------------------------------------
rng = np.random.default_rng(100 + SEED)
pop = by_fitness((rng.random((POPULATION, ITEMS)) < 0.25).astype(int))
history = [(fitness(pop)[0], fitness(pop).mean(), diversity(pop))]
snapshots = {0: pop}
for generation in range(1, GENERATIONS + 1):
    children = mutate(crossover(select_parents(POPULATION - 1), select_parents(POPULATION - 1)))
    pop = by_fitness(np.vstack([pop[:1], children]))        # elitism: the best survives unchanged
    history.append((fitness(pop)[0], fitness(pop).mean(), diversity(pop)))
    snapshots[generation] = pop
best, mean, mixed = np.array(history).T
optimum, optimal_genome = exact_optimum()

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["start", "middle", "end"], ["progress"] * 3], figsize=(10, 8),
                             height_ratios=[1.2, 1], layout="constrained")
order = np.argsort(-values / weights)                       # columns: best value per kg first
# colours for: empty, packed, packed but overweight, exact optimum, gap between the rows
palette = ListedColormap(["#e9e9e9", "C0", "C7", "C2", "white"])
for key, generation in [("start", 0), ("middle", min(20, GENERATIONS)), ("end", GENERATIONS)]:
    shown = snapshots[generation][:40]
    overweight = (shown @ weights > CAPACITY)[:, None]
    picture = np.vstack([3 * optimal_genome, np.full(ITEMS, 4), np.where(overweight, 2 * shown, shown)])
    picture = picture[:, order]
    ax[key].imshow(picture, cmap=palette, vmin=0, vmax=4, aspect="auto", interpolation="nearest")
    ax[key].set(title=f"generation {generation}", xlabel="items, best value per kg first", xticks=[])
    ax[key].set_yticks([0, 2, len(picture) - 1],
                       ["optimum", "best", "worst" if len(shown) == POPULATION else "40th"])
    ax[key].grid(False)
fig.legend(handles=[Patch(color=c, label=t) for c, t in [
    ("C0", "packed"), ("C7", "packed, but overweight in total"), ("C2", "exact optimum"),
    ("#e9e9e9", "not packed")]],
    loc="outside upper center", ncols=4)
for line, color, style, name in [(best / optimum, "C0", "-", "best fitness (% of optimum)"),
                                 (np.maximum(mean / optimum, 0), "C1", "-", "mean fitness (% of optimum)"),
                                 (mixed, "C6", "--", "diversity (% of the maximum)")]:
    ax["progress"].plot(100 * line, style, color=color, lw=2, label=name)
ax["progress"].axhline(100, color="C2", ls=":", lw=1.5, label="exact optimum")
ax["progress"].set(xlabel="generation", ylabel="percent", xlim=(0, GENERATIONS), ylim=(0, 106))
ax["progress"].legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=4)

hit = np.flatnonzero(best >= optimum)
print(f"best value / optimum     {pop[0] @ values} / {optimum}  ({best[-1] / optimum:.1%})")
print(f"best weight / capacity   {pop[0] @ weights} / {CAPACITY}")
print(f"optimum first reached    {f'generation {hit[0]}' if len(hit) else 'never'}")
print(f"diversity                {mixed[0]:.0%} at the start, {mixed[-1]:.0%} at the end")
print(f"fitness evaluations      {POPULATION + GENERATIONS * (POPULATION - 1)}")
plt.show()
