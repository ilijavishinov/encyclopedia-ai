"""Parsing: constituency & dependency trees.

Fills the CKY chart for a short sentence with a toy probabilistic grammar, lists every
tree with its probability, and turns one tree into dependency arrows by shift and reduce.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SENTENCE = "she saw the man with the telescope"  # or "... beard", "old men and women slept", "time flies like an arrow"
MORE_PHRASES = 0      # 0 to 3 extra phrases: in the park, on the hill, near the lake
VERB_SHARE = 0.55     # share of prepositional phrases that belong to the verb
WORDS_VOTE = False    # also use how well the words fit together
TREE = 1              # which tree to draw (1 = most probable)

LEXICON = {"she": {"Pron": 0.1}, "saw": {"V": 0.1}, "slept": {"V": 0.1}, "the": {"Det": 0.5}, "an": {"Det": 0.1},
           "with": {"P": 0.2}, "in": {"P": 0.2}, "on": {"P": 0.2}, "near": {"P": 0.2}, "old": {"A": 0.1},
           "and": {"C": 0.8}, "like": {"P": 0.1, "V": 0.02}, "time": {"N": 0.05, "V": 0.002},
           "flies": {"N": 0.01, "V": 0.02}}
LEXICON |= {w: {"N": 0.02} for w in "man telescope beard park hill lake men women arrow".split()}
# invented affinities: how much more often than chance does this phrase go with this head?
AFFINITY = {"saw telescope": 6, "man beard": 20, "saw park": 3, "telescope park": 0.3, "beard park": 0.1,
            "beard hill": 0.1, "beard lake": 0.1, "park hill": 4, "telescope hill": 0.3, "hill lake": 4, "park lake": 2,
            "telescope lake": 0.3}
v, n = 0.4 * VERB_SHARE, 0.4 * (1 - VERB_SHARE)     # the two rules that compete for prepositional phrases
# (parent, left, right): probability, which child is the head, label of the arrow to the other child
BINARY = {("S", "NP", "VP"): (0.95, 1, "nsubj"), ("VP", "V", "NP"): (0.7 * (1 - v), 0, "obj"),
          ("VP", "VP", "PP"): (v, 0, "obl"), ("NP", "Det", "N"): (0.5 * (1 - n), 1, "det"),
          ("NP", "NP", "PP"): (n, 0, "nmod"), ("PP", "P", "NP"): (1, 1, "case"), ("N", "A", "N"): (0.1, 1, "amod"),
          ("N", "N", "CN"): (0.1, 0, "conj"), ("CN", "C", "N"): (1, 1, "cc"), ("N", "N", "N"): (0.05, 1, "compound")}
UNARY = [("NP", "N", 0.2 * (1 - n)), ("NP", "Pron", 0.3 * (1 - n)), ("VP", "V", 0.3 * (1 - v)), ("S", "VP", 0.05)]


def cky(words):
    """chart[start, length][symbol] = list of trees, each a dict with probability, head word and arrows."""
    chart, cuts = {}, 0

    def add(cell, tree):
        cell.setdefault(tree["A"], []).append(tree)
        for A, B, p in UNARY:
            if B == tree["A"]:
                add(cell, {**tree, "A": A, "p": p * tree["p"]})

    for i, w in enumerate(words):
        chart[i, 1] = {}
        for A, p in LEXICON[w].items():
            add(chart[i, 1], dict(A=A, p=p, span=(i, 1), kids=[], head=i, arrows=[]))
    for length in range(2, len(words) + 1):
        for i in range(len(words) - length + 1):
            cell = chart[i, length] = {}
            for k in range(1, length):                         # every way to cut the span in two
                cuts += 1
                for (A, B, C), (p, head_child, label) in BINARY.items():
                    for x in chart[i, k].get(B, []):
                        for y in chart[i + k, length - k].get(C, []):
                            head, other = ((x, y), (y, x))[head_child]
                            pair = f"{words[head['head']]} {words[other['head']]}"
                            vote = AFFINITY.get(pair, 1) if WORDS_VOTE and C == "PP" else 1
                            add(cell, dict(A=A, p=p * x["p"] * y["p"] * vote, span=(i, length), kids=[x, y],
                                           head=head["head"],
                                           arrows=x["arrows"] + y["arrows"] + [(head["head"], other["head"], label)]))
    return chart, cuts


def shift_reduce(words, tree):
    """The steps that rebuild the arrows from left to right (-1 is the artificial ROOT)."""
    head = {d: h for h, d, _ in tree["arrows"]} | {tree["head"]: -1}
    missing = {h: list(head.values()).count(h) for h in range(-1, len(words))}     # arrows still to be drawn
    stack, waiting, steps = [-1], list(range(len(words))), []
    while waiting or len(stack) > 1:
        top, below = stack[-1], stack[-2] if len(stack) > 1 else None
        if below is not None and head.get(below) == top and not missing[below]:
            stack.pop(-2)
            missing[top] -= 1
            steps.append("left")
        elif below is not None and head.get(top) == below and not missing[top]:
            stack.pop()
            missing[below] -= 1
            steps.append("right")
        else:
            stack.append(waiting.pop(0))
            steps.append("shift")
    return steps


# --- compute ------------------------------------------------------------
words = SENTENCE.split() + " ".join(["in the park", "on the hill", "near the lake"][:MORE_PHRASES]).split()
chart, cuts = cky(words)
trees = sorted(chart[0, len(words)]["S"], key=lambda t: -t["p"])
share = np.array([t["p"] for t in trees]) / sum(t["p"] for t in trees)
tree = trees[min(TREE, len(trees)) - 1]
steps = shift_reduce(words, tree)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["chart"] * 2, ["arrows", "bars"]], figsize=(10, 8), height_ratios=[1.6, 1],
                             width_ratios=[2.2, 1], layout="constrained")
used = set()


def draw_edges(t):
    used.add(t["span"])
    x, y = t["span"][0] + (t["span"][1] - 1) / 2, t["span"][1]
    for kid in t["kids"]:
        ax["chart"].plot([x, kid["span"][0] + (kid["span"][1] - 1) / 2], [y, kid["span"][1]], "C0", lw=2)
        draw_edges(kid)


draw_edges(tree)
for (i, length), cell in chart.items():
    x = i + (length - 1) / 2
    color, alpha = ("C0", 0.25) if (i, length) in used else ("0.6", 0.3 if cell else 0.07)
    ax["chart"].add_patch(plt.Rectangle((x - 0.46, length - 0.42), 0.92, 0.84, color=color, alpha=alpha, lw=0))
    label = " ".join(A + (f"·{len(t)}" if len(t) > 1 else "") for A, t in cell.items() if A != "S" or i == 0)
    ax["chart"].text(x, length, label, ha="center", va="center", fontsize=8.5, zorder=5,
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
ax["chart"].set(title=f"CKY chart with tree {TREE} of {len(trees)}", xlim=(-0.6, len(words) - 0.4),
                ylim=(0.4, len(words) + 0.6), ylabel="words covered")
ax["chart"].set_xticks(range(len(words)), words, fontsize=11)
longest = max(abs(h - d) for h, d, _ in tree["arrows"])
for h, d, label in tree["arrows"]:
    a, height = np.linspace(0, np.pi, 50), 0.2 + 0.8 * abs(h - d) / longest
    ax["arrows"].plot((h + d) / 2 + (h - d) / 2 * np.cos(a), height * np.sin(a)**0.7, "C2", lw=1.8)
    ax["arrows"].plot(d, 0.02, "v", color="C2")
    ax["arrows"].text((h + d) / 2, height + 0.02, label, ha="center", fontsize=8.5)
ax["arrows"].set(title="the same tree as dependencies (▼ = dependent)", yticks=[], ylim=(0, 1.2))
ax["arrows"].set_xticks(range(len(words)), words, rotation=45 if len(words) > 8 else 0)
for a in (ax["chart"], ax["arrows"]):
    a.grid(False)
top = min(14, len(trees))
ax["bars"].bar(range(1, top + 1), share[:top], color=["C0" if k == TREE - 1 else "0.75" for k in range(top)])
ax["bars"].set(title="probability of each reading", xlabel="tree", xlim=(0.4, max(top, 4) + 0.6))

print(f"{len(words)} words, {len(trees)} trees, {cuts} cuts tried")
for k in range(min(5, len(trees))):
    attached = [f"{words[h]}->{words[d]}" for h, d, label in trees[k]["arrows"] if label in ("obl", "nmod", "amod", "conj")]
    print(f"tree {k + 1}: {share[k]:.0%}  {', '.join(attached)}")
print(f"shift-reduce, {len(steps)} steps: {' '.join(steps)}")
plt.show()
