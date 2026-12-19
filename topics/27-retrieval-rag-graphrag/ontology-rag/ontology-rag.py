"""Ontology-grounded RAG.

Checks fourteen extracted facts about a wind farm against a small ontology, answers questions
from what is left, and simulates how much such checks improve a noisy extraction.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
QUESTION = "failed"      # failed, located, inspected, trained
CHECK_TYPES = True       # reject facts whose types do not fit, flip those that only fit backwards
MERGE_NAMES = True       # "gearbox of turbine 7" and "G7" are the same thing
USE_HIERARCHY = True     # a gearbox is a component
UNKNOWN = "keep"         # relation not in the ontology: keep (unverified) or drop
CLASSES = 5              # simulation: 1 to 12 classes in the ontology
COVERAGE = 0.8           # simulation: share of the facts whose relation the ontology knows
SEED = 6

PARENT = {"Turbine": "Asset", "Gearbox": "Component", "Blade": "Component", "Sensor": "Component",
          "Technician": "Person", "Asset": "Equipment", "Component": "Equipment"}
RELATIONS = {"located at": ("Asset", "Site"), "part of": ("Component", "Asset"),     # relation: (domain, range)
             "failed with": ("Component", "Fault"), "inspected by": ("Equipment", "Technician")}
TYPE = {"T7": "Turbine", "T9": "Turbine", "T12": "Turbine", "G7": "Gearbox", "gearbox of turbine 7": "Gearbox",
        "B9": "Blade", "S3": "Sensor", "North Ridge": "Site", "South Bay": "Site", "bearing wear": "Fault",
        "lightning": "Fault", "Ana Ruiz": "Technician", "Bo Tran": "Technician"}
EXTRACTED = [("T7", "located at", "North Ridge", True), ("G7", "part of", "T7", True),
             ("G7", "inspected by", "Ana Ruiz", True), ("gearbox of turbine 7", "failed with", "bearing wear", True),
             ("T9", "located at", "North Ridge", True), ("B9", "part of", "T9", True),
             ("B9", "failed with", "lightning", True), ("Ana Ruiz", "inspected by", "T9", False),
             ("bearing wear", "located at", "North Ridge", False), ("T12", "located at", "North Ridge", False),
             ("S3", "part of", "T12", True), ("S3", "failed with", "Bo Tran", False),
             ("T12", "inspected by", "Bo Tran", True), ("Ana Ruiz", "trained", "Bo Tran", True)]


def is_a(cls, wanted):
    """Walk up the class hierarchy."""
    while cls != wanted and cls in PARENT:
        cls = PARENT[cls]
    return cls == wanted


def check(s, p, o):
    """Returns (verdict, subject, object)."""
    if p not in RELATIONS:
        return ("unverified" if UNKNOWN == "keep" else "dropped: unknown relation"), s, o
    domain, range_ = RELATIONS[p]
    if not CHECK_TYPES or (is_a(TYPE[s], domain) and is_a(TYPE[o], range_)):
        return "ok", s, o
    if is_a(TYPE[o], domain) and is_a(TYPE[s], range_):
        return "flipped", o, s
    return f"dropped: {p} joins {domain} to {range_}", s, o


name = lambda n: "G7" if MERGE_NAMES and n == "gearbox of turbine 7" else n
graph, report = set(), []
for s, p, o, true in EXTRACTED:
    verdict, a, b = check(s, p, o)
    true = true != (verdict == "flipped")          # a reversed fact becomes true when it is turned around
    report.append((verdict, f"{s} - {p} - {o}", true))
    if not verdict.startswith("dropped"):
        graph.add((name(a), p, name(b)))

has_type = lambda n, cls: is_a(TYPE[n], cls) if USE_HIERARCHY else TYPE[n] == cls
at_ridge = {s for s, p, o in graph if p == "located at" and o == "North Ridge"}
on_ridge = {s for s, p, o in graph if p == "part of" and o in at_ridge}
QUESTIONS = {            # text, answer found in the graph, right answer
    "failed": ("Which components failed at North Ridge?",
               {s for s, p, _ in graph if p == "failed with" and has_type(s, "Component") and s in on_ridge}, {"B9", "G7"}),
    "located": ("What is located at North Ridge?", at_ridge, {"T7", "T9"}),
    "inspected": ("What did Ana Ruiz inspect?",
                  {s for s, p, o in graph if p == "inspected by" and o == "Ana Ruiz"}, {"G7", "T9"}),
    "trained": ("Who trained Bo Tran?", {s for s, p, o in graph if p == "trained" and o == "Bo Tran"}, {"Ana Ruiz"}),
}
text, answer, truth = QUESTIONS[QUESTION]


def simulate(error_rate, n_classes, coverage, n=20000):
    """Random facts between 12 fine types, seen through an ontology with n_classes coarser classes."""
    rng = np.random.default_rng(SEED)
    r = rng.integers(24, size=n)                   # 24 relations, each with its own domain and range
    domain, range_ = (r * 5) % 12, (r * 7 + 3) % 12
    s, o = domain.copy(), range_.copy()
    wrong, kind = rng.random(n) < error_rate, rng.random(n)
    other, reverse, relation = wrong & (kind < 0.5), wrong & (kind >= 0.5) & (kind < 0.75), wrong & (kind >= 0.75)
    o[other] = rng.integers(12, size=other.sum())
    s[reverse], o[reverse] = range_[reverse], domain[reverse]
    r[relation] = (r[relation] + rng.integers(1, 24, relation.sum())) % 24
    domain, range_ = (r * 5) % 12, (r * 7 + 3) % 12
    cls = lambda t: t * n_classes // 12
    fits = (cls(s) == cls(domain)) & (cls(o) == cls(range_))
    kept = fits & (rng.random(n) < coverage)
    return dict(raw=(~wrong).mean(), precision=(kept & ~wrong).sum() / kept.sum(), recall=(kept & ~wrong).mean(),
                caught=(wrong & ~fits).sum() / max(wrong.sum(), 1))


rates = np.linspace(0, 0.6, 25)
runs = [simulate(e, CLASSES, COVERAGE) for e in rates]
caught = [simulate(0.3, k, COVERAGE)["caught"] for k in range(1, 13)]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained", width_ratios=[1.5, 1.1, 1])
for i, (verdict, triple, true) in enumerate(report):
    color = "C7" if verdict.startswith("dropped") else "C2" if verdict in ("ok", "flipped") else "C3"
    ax[0].text(0, -i, triple, fontsize=8.5, color="0.6" if color == "C7" else "k")
    ax[0].text(1, -i, verdict + ("" if true or color == "C7" else "  (but false!)"), fontsize=8.5, color=color, ha="right")
ax[0].set(title="extracted facts and what the ontology says", xlim=(0, 1), ylim=(-len(report) + 0.3, 0.8))
ax[0].axis("off")
ax[1].plot(rates, [r["raw"] for r in runs], color="0.5", label="no ontology: precision = recall")
ax[1].plot(rates, [r["precision"] for r in runs], color="C0", label="checked: precision")
ax[1].plot(rates, [r["recall"] for r in runs], color="C1", label="checked: recall")
ax[1].set(title=f"simulation, {CLASSES} classes, {COVERAGE:.0%} coverage", xlabel="share of wrong extractions", ylim=(0, 1.03))
ax[1].legend(loc="lower left")
ax[2].bar(range(1, 13), caught, color=["C0" if k == CLASSES else "0.75" for k in range(1, 13)])
ax[2].set(title="share of errors caught", xlabel="classes in the ontology", ylim=(0, 1.03), xticks=range(1, 13))

kept = [(v, t) for v, _, t in report if not v.startswith("dropped")]
print(text)
print(f"   from the graph: {', '.join(sorted(answer)) or 'nothing found'}   (right: {', '.join(sorted(truth))})")
print(f"facts kept: {len(kept)} of {len(report)}, of which true: {sum(t for _, t in kept)}")
run = simulate(0.3, CLASSES, COVERAGE)
print(f"simulation with 30% errors: {run['caught']:.0%} caught, precision {run['raw']:.0%} -> {run['precision']:.0%}, "
      f"recall {run['raw']:.0%} -> {run['recall']:.0%}")
plt.show()
