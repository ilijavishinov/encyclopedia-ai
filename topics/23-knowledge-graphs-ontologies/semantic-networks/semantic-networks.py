"""Semantic networks, frames & expert systems.

Looks up a property by climbing "is a" links, with and without exceptions, and runs a
tiny rule base with MYCIN's certainty factors.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
WHO = "Tweety"           # any key of NETWORK
PROPERTY = "flies"       # flies, breathes, sings, swims, colour, lays eggs, bites
EXCEPTIONS = True        # True: the most specific value wins (frames); False: collect all (strict logic)
CHAINS = 0.8             # certainty that the bacteria grow in chains, -1 to 1
SORE_THROAT = 1.0        # certainty of a sore throat, 0 to 1
COUNT_TWICE = False      # enter the first rule twice by mistake?
THRESHOLD = 0.2          # MYCIN ignores a rule whose conditions are not above this

NETWORK = {              # name: (parent, own facts, position in the drawing)
    "Animal": (None, {"breathes": "yes"}, (.5, .9)),
    "Bird": ("Animal", {"flies": "yes", "lays eggs": "yes"}, (.25, .63)),
    "Fish": ("Animal", {"swims": "yes"}, (.8, .63)),
    "Canary": ("Bird", {"sings": "yes", "colour": "yellow"}, (.08, .36)),
    "Penguin": ("Bird", {"flies": "no", "swims": "yes"}, (.45, .36)),
    "Shark": ("Fish", {"bites": "yes"}, (.8, .36)),
    "Tweety": ("Canary", {}, (.08, .1)),
    "Opus": ("Penguin", {}, (.45, .1)),
}


def look_up(concept, prop, exceptions=True):
    """Climb the "is a" links. Returns the path and every value that was found on it."""
    path, values = [], []
    while concept:
        parent, own, _ = NETWORK[concept]
        path.append(concept)
        if prop in own:
            values.append((concept, own[prop]))
            if exceptions:
                break            # the first value is the most specific one
        concept = parent
    return path, values


def rule(strength, *conditions):
    """An "and" is as certain as its weakest condition; the rule passes on a part of that."""
    weakest = min(conditions)
    return strength * weakest if weakest > THRESHOLD else 0.0


def combine(x, y):
    """Two rules for the same conclusion: the second fills part of the remaining doubt."""
    return x + y * (1 - x)


def diagnose(chains, sore_throat, twice=False):
    gram_positive, round_shape = 1.0, 1.0
    r1 = rule(0.7, gram_positive, round_shape, chains)     # chains -> streptococcus
    r2 = rule(0.7, gram_positive, round_shape, -chains)    # clumps -> staphylococcus
    r3 = rule(0.4, sore_throat)                            # sore throat -> streptococcus (made up)
    if twice:
        r1 = combine(r1, r1)
    return combine(r1, r3), r2


# --- compute ------------------------------------------------------------
path, values = look_up(WHO, PROPERTY, EXCEPTIONS)
answers = {v for _, v in values}
answer = "unknown" if not answers else answers.pop() if len(answers) == 1 else "contradiction"
strep, staph = diagnose(CHAINS, SORE_THROAT, COUNT_TWICE)
grid = np.linspace(-1, 1, 401)
curves = np.array([diagnose(c, SORE_THROAT, COUNT_TWICE) for c in grid])
copies = np.arange(1, 9)                                   # the same 0.7 rule entered n times

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["net", "net"], ["cf", "twice"]], figsize=(9, 7.4), height_ratios=[1.4, 1],
                             layout="constrained")
for name, (parent, own, (x, y)) in NETWORK.items():
    on_path, has_value = name in path, name in dict(values)
    if parent:
        lit = on_path and parent in path
        ax["net"].annotate("", NETWORK[parent][2], (x, y), arrowprops=dict(
            arrowstyle="-|>", color="C0" if lit else "0.6", lw=3 if lit else 1.2, shrinkA=13, shrinkB=13))
    ax["net"].text(x, y, name, ha="center", va="center", weight="bold", color="w" if on_path else "k",
                   bbox=dict(boxstyle="round", fc="C2" if has_value else "C0" if on_path else "w", ec="0.5"))
    facts = "\n".join(f"{k}: {v}" for k, v in own.items())
    ax["net"].text(x + .065, y, facts, va="center", fontsize=8.5, color="0.35")
ax["net"].set(title=f"{WHO}, {PROPERTY}?  Answer: {answer}", xlim=(0, 1), ylim=(0, 1))
ax["net"].axis("off")

for k, (name, value, color) in enumerate([("streptococcus", strep, "C6"), ("staphylococcus", staph, "C3")]):
    jump = np.abs(np.diff(curves[:, k], prepend=curves[0, k])) > 0.05
    ax["cf"].plot(grid, np.where(jump, np.nan, curves[:, k]), color=color, label=name)
    ax["cf"].plot(CHAINS, value, "o", color=color)
ax["cf"].set(title="certainty factors", xlabel="certainty: grows in chains",
             ylabel="certainty of the conclusion", ylim=(0, 1.02))
ax["cf"].legend()
ax["twice"].bar(copies, 1 - (1 - 0.7)**copies, color="C1")
ax["twice"].set(title="one 0.7 rule entered n times", xlabel="n copies (no new evidence)", ylabel="certainty",
                ylim=(0, 1.02))

print("path            ", " -> ".join(path), f"({len(path) - 1} links climbed)")
print("values found    ", values or "none", "-> answer:", answer)
print(f"facts stored     {sum(len(own) for _, own, _ in NETWORK.values())}")
inherited = [{p for c in look_up(name, None, False)[0] for p in NETWORK[c][1]} for name in NETWORK]
print(f"  copied to all  {sum(map(len, inherited))}")
print(f"streptococcus    {strep:.2f}")
print(f"staphylococcus   {staph:.2f}")
plt.show()
