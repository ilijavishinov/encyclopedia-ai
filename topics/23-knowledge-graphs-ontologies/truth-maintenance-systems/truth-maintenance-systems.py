"""Truth maintenance: take a fact back, and see which conclusions fall with it.

Every conclusion stores its reasons. Three kinds of bookkeeping are compared after some facts are switched,
and the ATMS label (smallest sets of assumptions that are enough) is computed for every statement.
"""
from itertools import combinations

import matplotlib.pyplot as plt

# --- knobs (same as on the page) ---------------------------------------
START = {"feathers", "keeper", "nothing wrong", "cage open"}   # assumptions that are on at first
SWITCH = ["feathers", "keeper"]   # switched one after the other; also: "wing broken", "on ground", ...

ASSUMPTIONS = ["feathers", "keeper", "nothing wrong", "wing broken", "on ground", "cage open"]
RULES = [("bird", {"feathers"}), ("bird", {"keeper"}), ("flies", {"bird", "nothing wrong"}),
         ("escaped", {"flies", "cage open"}), ("alarm", {"escaped"}), ("search", {"alarm"}),
         ("alarm", {"search"}),                                # alarm and search can hold each other up
         ("CONTRADICTION", {"wing broken", "nothing wrong"}), ("CONTRADICTION", {"flies", "on ground"})]
CONCLUSIONS = ["bird", "flies", "escaped", "alarm", "search", "CONTRADICTION"]


def closure(beliefs):
    """Add everything that follows, until nothing new appears."""
    beliefs = set(beliefs)
    while new := {c for c, reasons in RULES if reasons <= beliefs} - beliefs:
        beliefs |= new
    return beliefs


def update(old, active, method):
    """Beliefs after the set of active assumptions has changed."""
    if method == "TMS":                                        # only support that starts at the assumptions
        return closure(active)
    beliefs = (old - set(ASSUMPTIONS)) | active
    if method == "naive":                                      # drop what has no complete justification
        while bad := {c for c in beliefs - active if not any(c == d and r <= beliefs for d, r in RULES)}:
            beliefs -= bad
    return closure(beliefs)                                    # "no TMS" never drops anything


def atms_label(statement):
    """Smallest sets of assumptions that give the statement without a contradiction."""
    found = []
    for size in range(len(ASSUMPTIONS) + 1):
        for env in map(set, combinations(ASSUMPTIONS, size)):
            world = closure(env)
            consistent = statement == "CONTRADICTION" or "CONTRADICTION" not in world
            if statement in world and consistent and not any(e <= env for e in found):
                found.append(env)
    return found


# --- compute ------------------------------------------------------------
METHODS = ["TMS", "naive", "no TMS"]
history = {}
for method in METHODS:
    active, beliefs = set(START), closure(START)
    history[method] = [(beliefs, closure(active))]
    for name in SWITCH:
        active ^= {name}                                       # on -> off, off -> on
        beliefs = update(beliefs, active, method)
        history[method].append((beliefs, closure(active)))     # what is believed, what really has a reason

# --- draw ---------------------------------------------------------------
steps = ["start"] + [f"switch\n{s}" for s in SWITCH]
rows = ASSUMPTIONS + CONCLUSIONS
fig, axes = plt.subplots(1, 3, figsize=(10, 5.2), layout="constrained", sharey=True)
for ax, method in zip(axes, METHODS):
    for x, (beliefs, justified) in enumerate(history[method]):
        for y, name in enumerate(rows):
            color = "white"
            if name in beliefs:
                color = "C2" if name in ASSUMPTIONS else "C0" if name in justified else "C1"
                color = "C7" if name == "CONTRADICTION" else color
            ax.add_patch(plt.Rectangle((x - 0.45, y - 0.42), 0.9, 0.84, facecolor=color, edgecolor="0.6"))
    ax.set(title=method, xlim=(-0.6, len(steps) - 0.4), ylim=(len(rows) - 0.4, -0.6))
    ax.set_xticks(range(len(steps)), steps)
    ax.set_yticks(range(len(rows)), rows)
    ax.grid(False)
fig.suptitle("green: assumption IN   blue: conclusion IN   "
             "orange: believed without a reason   red: contradiction")

for method in METHODS:
    beliefs, justified = history[method][-1]
    print(f"{method:7s} {len(beliefs - {'CONTRADICTION'})} of 11 statements believed, "
          f"{len(beliefs - justified)} without a reason")
for statement in CONCLUSIONS:
    print(f"{statement:14s}", "  or  ".join("{" + ", ".join(sorted(e)) + "}" for e in atms_label(statement)))
plt.show()
