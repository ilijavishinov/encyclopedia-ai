"""Knowledge graph completion by rule mining (in the style of AMIE).

Simulates a small town, hides part of its facts, counts how well every short
rule fits the rest, and uses the good rules to fill the gaps.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MISSING = 0.4         # share of facts that are not in the graph
MIN_SUPPORT = 5
CONFIDENCE = "pca"    # pca (gaps do not count) or std (gaps count as wrong)
THRESHOLD = 0.6       # keep rules with a confidence above this
USE_SCHEMA = True     # one spouse, one home, one birthplace per person
SEED = 1

RELATIONS = ["marriedTo", "childOf", "livesIn", "bornIn"]
CITIES = 8


def make_town(rng):
    """30 couples with children. Returns one yes/no matrix per relation; the last 8 columns are cities."""
    def city():
        return int(CITIES * rng.random() ** 1.3)      # low numbers are bigger cities
    home, born, married, child = [], [], [], []
    for _ in range(30):
        a, b = len(home), len(home) + 1
        home_a = city()
        home += [home_a, home_a if rng.random() < 0.92 else city()]
        born += [home[p] if rng.random() < 0.45 else city() for p in (a, b)]
        married += [(a, b), (b, a)]
        for _ in range(rng.integers(1, 4)):
            c = len(home)
            born.append(home_a if rng.random() < 0.8 else city())
            home.append(home_a if rng.random() < 0.65 else city())
            child += [(c, a), (c, b)]
    people = len(home)
    facts = np.zeros((4, people + CITIES, people + CITIES), bool)
    facts[0][tuple(np.transpose(married))] = True
    facts[1][tuple(np.transpose(child))] = True
    facts[2][np.arange(people), people + np.array(home)] = True
    facts[3][np.arange(people), people + np.array(born)] = True
    return facts, people


def link_name(k, x, y):
    """Links 0..3 are the relations forwards, 4..7 the same backwards."""
    return f"{RELATIONS[k % 4]}({x},{y})" if k < 4 else f"{RELATIONS[k % 4]}({y},{x})"


def mine(graph, truth, people):
    """Score every rule with one or two links in the condition against every conclusion."""
    links = [*graph, *graph.transpose(0, 2, 1)]
    bodies = {(a,): links[a] for a in range(8)}
    for a in range(8):
        for b in range(8):
            if b != (a + 4) % 8:                      # going there and straight back says nothing
                bodies[a, b] = (links[a].astype(int) @ links[b]) > 0
    rules = []
    for body, pairs in bodies.items():
        pairs = pairs.copy()
        pairs[people:] = False                        # x is always a person
        np.fill_diagonal(pairs, False)
        if not pairs.any():
            continue
        to_city = pairs[:, people:].any()
        for r in range(4):
            if body == (r,) or to_city != (r >= 2):
                continue
            support = (pairs & graph[r]).sum()
            if support:
                knows_some = graph[r].any(1)          # people for whom the graph has at least one value of r
                rules.append(dict(body=body, head=r, pairs=pairs, support=support, std=support / pairs.sum(),
                                  pca=support / pairs[knows_some].sum(),
                                  true=(pairs & truth[r]).sum() / pairs.sum()))
    return rules


def describe(rule):
    ends = [("x", "y")] if len(rule["body"]) == 1 else [("x", "z"), ("z", "y")]
    return " & ".join(link_name(k, *e) for k, e in zip(rule["body"],
                                                       ends)) + f" -> {RELATIONS[rule['head']]}(x,y)"


def complete(rules, graph):
    """Every missing pair gets the confidence of the best rule that predicts it."""
    score = np.zeros(graph.shape)
    for u in rules:
        score[u["head"]] = np.maximum(score[u["head"]], u["pairs"] * u[CONFIDENCE])
    score[graph] = 0
    if USE_SCHEMA:
        # at most one value: skip known people, keep the best guess
        for r in (0, 2, 3):
            score[r][graph[r].any(1)] = 0
            best = np.zeros_like(score[r], bool)
            best[np.arange(len(best)), score[r].argmax(1)] = True
            score[r][~best] = 0
    return score


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
truth, people = make_town(rng)
graph = truth & (rng.random(truth.shape) >= MISSING)
rules = [u for u in mine(graph, truth, people) if u["support"] >= MIN_SUPPORT]
rules.sort(key=lambda u: (-u[CONFIDENCE], -u["support"]))
score, gaps = complete(rules, graph), truth & ~graph

thresholds = np.linspace(0, 0.95, 20)
predicted = [(score >= max(t, 1e-9)) for t in thresholds]
precision = [p[truth].sum() / p.sum() if p.any() else np.nan for p in predicted]
recall = [p[gaps].sum() / max(1, gaps.sum()) for p in predicted]
kept = score >= max(THRESHOLD, 1e-9)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4.4), layout="constrained")
true = np.array([u["true"] for u in rules])
for key, color, label in [("std", "C1", "standard confidence"), ("pca", "C0", "PCA confidence")]:
    left.scatter(true, [u[key] for u in rules], s=[8 + 3 * u["support"] for u in rules], color=color,
                 label=label)
left.plot([0, 1], [0, 1], "k--", lw=1, label="estimate = truth")
left.axhline(THRESHOLD, color="C4", ls=":", label="threshold")
left.set(title=f"{len(rules)} rules, {MISSING:.0%} of the facts missing",
         xlabel="how often the rule is really true",
         ylabel="estimated confidence")
left.legend(fontsize=8)
right.plot(thresholds, precision, color="C2", label="precision: new facts that are true")
right.plot(thresholds, recall, color="C6", label="recall: missing facts recovered")
right.axvline(THRESHOLD, color="C4", ls=":")
right.set(title="filling the gaps", xlabel="confidence threshold", ylabel="share", ylim=(0, 1.05))
right.legend(fontsize=8)

print(f"{graph.sum()} facts stored, {gaps.sum()} missing, {len(rules)} rules with support >= {MIN_SUPPORT}")
print(f"{'rule':<58}{'support':>8}{'std':>6}{'PCA':>6}{'true':>6}")
for u in rules[:8]:
    print(f"{describe(u):<58}{u['support']:>8}{u['std']:>6.0%}{u['pca']:>6.0%}{u['true']:>6.0%}")
off = [np.mean([abs(u[k] - u["true"]) for u in rules]) for k in ("std", "pca")]
print(f"average distance to the truth: standard {off[0]:.2f}, PCA {off[1]:.2f}")
if kept.any():
    print(f"threshold {THRESHOLD}: {kept.sum()} new facts, {kept[truth].sum() / kept.sum():.0%} true, "
          f"{kept[gaps].sum() / max(1, gaps.sum()):.0%} of the gaps filled")
plt.show()
