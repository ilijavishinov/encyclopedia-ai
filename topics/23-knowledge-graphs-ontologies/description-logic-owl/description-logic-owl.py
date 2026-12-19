"""Description logic & OWL reasoning: a tableau reasoner.

To prove "every Margherita is vegetarian" the program tries to build a Margherita that is not.
If every branch of the search ends in a contradiction, the claim is proven.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
QUESTION = "vegetarian?"     # vegetarian?, with ham?, a pizza?, exists?
ONLY_THESE = True            # "Margherita has only mozzarella or tomato" (closes the list)
DISJOINT = True              # "mozzarella and tomato are not meat"
HAM_IS_MEAT = True
IRRELEVANT = 2               # irrelevant either-or statements, 0 to 7
BACKJUMPING = False

# A concept is a name "A", its negation ("not", "A"), or ("and"/"or", C, D), ("some", C), ("all", C).
# "some"/"all" speak about the toppings.
VEGETARIAN = ("and", "Pizza", ("all", ("not", "Meat")))
SUBCLASS = {"Margherita": ["Pizza", ("some", "Mozzarella"), ("some", "Tomato")]
            + ([("all", ("or", "Mozzarella", "Tomato"))] if ONLY_THESE else []),
            "Mozzarella": [("not", "Meat")] if DISJOINT else [],
            "Tomato": [("not", "Meat")] if DISJOINT else [],
            "Ham": ["Meat"] if HAM_IS_MEAT else []}
EQUIVALENT = {"VegPizza": VEGETARIAN}
QUESTIONS = {                # each question becomes: can something with this description exist?
    "vegetarian?": (["Margherita", ("not", "VegPizza")], "every Margherita is vegetarian", True),
    "with ham?": (["VegPizza", ("some", "Ham")], "a vegetarian pizza with ham can exist", False),
    "a pizza?": (["Margherita", ("not", "Pizza")], "every Margherita is a pizza", True),
    "exists?": (["Margherita"], "a Margherita can exist", False),
}
EXTRA = [("or", f"choice{i}a", f"choice{i}b") for i in range(8)]


def negate(c):
    """Push "not" inwards until it stands only in front of names."""
    if isinstance(c, str):
        return ("not", c)
    kind, *parts = c
    if kind == "not":
        return parts[0]
    return ({"and": "or", "or": "and", "some": "all", "all": "some"}[kind], *map(negate, parts))


def add(world, i, concept, deps):
    """Write a concept on individual i. Returns the choices involved if this is a contradiction."""
    if concept in world[i]:
        return None
    world[i][concept] = deps
    if isinstance(concept, str) or concept[0] == "not":
        opposite = negate(concept)
        if opposite in world[i]:
            return deps | world[i][opposite]
    return None


def saturate(world):
    """Apply all rules that leave no choice. Individual 0 is x, the others are its toppings."""
    changed = True
    while changed:
        changed = False
        for i in range(len(world)):
            for c, deps in list(world[i].items()):
                if isinstance(c, str):
                    definition = [EQUIVALENT[c]] if c in EQUIVALENT else []
                    todo = [(i, d) for d in SUBCLASS.get(c, []) + definition]
                elif c[0] == "not" and c[1] in EQUIVALENT:
                    todo = [(i, negate(EQUIVALENT[c[1]]))]
                elif c[0] == "and":
                    todo = [(i, d) for d in c[1:]]
                elif c[0] == "all" and i == 0:
                    todo = [(j, c[1]) for j in range(1, len(world))]
                else:
                    todo = []
                for j, d in todo:
                    changed |= d not in world[j]
                    clash = add(world, j, d, deps | (world[j]["_made_by"] if j else frozenset()))
                    if clash is not None:
                        return clash
    return None


def search(world, tree, parent, jump):
    """Returns (possible world or None, the choices that the failure depends on)."""
    while True:
        clash = saturate(world)
        if clash is not None:
            tree.append((parent, "closed"))
            return None, clash
        # 1. an undecided "or": try both cases
        for i, facts in enumerate(world):
            for c, deps in facts.items():
                if c[0] == "or" and not any(d in facts for d in c[1:]):
                    return branch(world, i, c, deps, tree, parent, jump)
        # 2. a missing topping: invent one
        for c, deps in world[0].items():
            if c[0] == "some" and not any(c[1] in topping for topping in world[1:]):
                world.append({c[1]: deps, "_made_by": deps})
                break
        else:
            tree.append((parent, "world"))
            return world, frozenset()


def branch(world, i, choice, deps, tree, parent, jump):
    tree.append((parent, "or"))
    me, blame = len(tree) - 1, deps
    for case in choice[1:]:
        copy = [dict(facts) for facts in world]
        clash = add(copy, i, case, deps | {me})
        if clash is not None:
            tree.append((me, "closed"))
        else:
            found, clash = search(copy, tree, me, jump)
            if found:
                return found, frozenset()
        if jump and me not in clash:
            return None, clash               # this choice was not to blame: skip the other case
        blame |= clash - {me}
    return None, blame


def solve(goal, extra, jump):
    tree = []
    world, _ = search([{c: frozenset() for c in EXTRA[:extra] + goal}], tree, None, jump)
    return world, tree, sum(kind != "or" for _, kind in tree)


# --- compute ------------------------------------------------------------
goal, claim, is_proof = QUESTIONS[QUESTION]
world, tree, n_branches = solve(goal, IRRELEVANT, BACKJUMPING)
sizes = np.arange(8)
cost = {jump: [solve(goal, n, jump)[2] for n in sizes] for jump in (False, True)}

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4), width_ratios=[1.5, 1], layout="constrained")
children = {i: [j for j, (p, _) in enumerate(tree) if p == i] for i in [None, *range(len(tree))]}
place, leaves = {}, 0


def layout(i, depth):
    global leaves
    if children[i]:
        place[i] = (np.mean([layout(j, depth + 1) for j in children[i]]), -depth)
    else:
        place[i] = (leaves, -depth)
        leaves += 1
    return place[i][0]


layout(0, 0)
for i, (parent, kind) in enumerate(tree):
    if parent is not None:
        left.plot(*zip(place[parent], place[i]), color="0.6", lw=1, zorder=1)
for kind, color, label in [("or", "C0", '"or": two cases'), ("closed", "C7", "contradiction"),
                           ("world", "C2", "possible world")]:
    spots = [place[i] for i, (_, k) in enumerate(tree) if k == kind]
    if spots:
        left.scatter(*zip(*spots), color=color, s=45, label=label, zorder=2)
left.set_title(f"search tree: {n_branches} branches")
left.legend(loc="upper left")
left.axis("off")
left.margins(y=0.15)
right.semilogy(sizes, cost[False], "o-", color="C7", base=2, label="try everything")
right.semilogy(sizes, cost[True], "o--", color="C0", base=2, label="with backjumping")
right.set(title="price of irrelevant choices", xlabel="irrelevant either-or statements", ylabel="branches")
right.legend()

verdict = ("NOT PROVEN" if world else "PROVEN") if is_proof else ("YES" if world else "IMPOSSIBLE")
print(f"claim: {claim}: {verdict}")
if world:
    print("possible world found:")
    for i, facts in enumerate(world):
        names = [c for c in facts if isinstance(c, str) and c[0] != "_" and not c.startswith("choice")]
        print(f"   {'x' if i == 0 else f't{i}'}: {', '.join(names)}")
print(f"branches finished: {n_branches}")
print(f"for 0 to 7 irrelevant choices: {cost[False]}, with backjumping {cost[True]}")
plt.show()
