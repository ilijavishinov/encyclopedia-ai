"""Ontology engineering: competency questions as tests.

Generates people with jobs, stores them in models of growing detail, and runs
five competency questions as queries. Wrong models give wrong answers.
"""
from itertools import product

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
JOBS_PER_PERSON = 2.0   # average, 1 to 4
IN_SCOPE = [1, 2, 3, 4, 5]  # competency questions the model must pass
N_PEOPLE = 80
SEED = 4

ORGS = ["Science", "Arts", "Physics", "Biology", "History", "Music"]
FACULTY_OF = {0: 0, 1: 1, 2: 0, 3: 0, 4: 1, 5: 1}
ROLES = ["Lecturer", "Professor", "Technician", "Secretary"]
ACADEMIC = {0, 1}
YEARS = [2004, 2008, 2012, 2016, 2020]
QUESTIONS = ["Who has worked at X?", "Who has been R at X?", "Who was R at X in year Y?",
             "Who has worked anywhere in faculty F?", "Which academics have worked at X?"]
PATTERNS = {            # modelling decision: number of terms it adds
    "employment node": 2, "dates": 2, "part of": 3, "kinds of roles": 2}


def generate(jobs_per_person, rng):
    """Each person is a list of jobs (organisation, role, start, end)."""
    people = []
    for _ in range(N_PEOPLE):
        k = 1 if jobs_per_person == 1 else int(np.clip(round(jobs_per_person + 0.8 * rng.normal()), 1, 7))
        year, jobs = 2000 + rng.integers(6), []
        for _ in range(k):
            length = 2 + rng.integers(max(2, round(14 / k)))
            org = rng.integers(2) if rng.random() < 0.2 else 2 + rng.integers(4)
            role = rng.choice(4, p=[0.35, 0.25, 0.2, 0.2])
            jobs.append((int(org), int(role), int(year), int(min(2025, year + length))))
            year += length + (rng.random() < 0.3)
            if year > 2023:
                break
        people.append(jobs)
    return people


def answers(people, model):
    """All (question, person, parameters) that the queries return under this model."""
    out = set()
    for who, jobs in enumerate(people):
        if "employment node" in model:     # organisation, role and dates hang on the same job
            facts = [(org, role, (a, b)) for org, role, a, b in jobs]
        else:                              # separate links: every organisation goes with every role
            facts = [(j1[0], j2[1], j3[2:]) for j1, j2, j3 in product(jobs, repeat=3)]
        for org, role, (start, end) in facts:
            out.add((1, who, org))
            out.add((2, who, org, role))
            out.update((3, who, org, role, y) for y in YEARS if "dates" not in model or start <= y < end)
            if org < 2:
                out.add((4, who, org))
            if "part of" in model:
                out.add((4, who, FACULTY_OF[org]))
            if "kinds of roles" in model and role in ACADEMIC:
                out.add((5, who, org))
    return out


def score(people, model):
    """Precision and recall of every question against the complete model (= the truth)."""
    got, truth = answers(people, model), answers(people, set(PATTERNS))
    table = []
    for q in range(1, 6):
        g, t = {a for a in got if a[0] == q}, {a for a in truth if a[0] == q}
        table.append((len(g & t) / len(g) if g else 0, len(g & t) / len(t)))
    return np.array(table)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
people = generate(JOBS_PER_PERSON, rng)
steps = [set(), {"employment node"}, {"employment node", "dates"},
         {"employment node", "dates", "part of"}, set(PATTERNS)]
scores = [score(people, m) for m in steps]

# the smallest model that passes: try all 16 combinations of patterns
models = [{p for p, on in zip(PATTERNS, bits) if on} for bits in product([0, 1], repeat=4)]
passing = [m for m in models if np.all(score(people, m)[[q - 1 for q in IN_SCOPE]] == 1)]
smallest = min(passing, key=lambda m: sum(PATTERNS[p] for p in m))

averages = np.arange(1, 4.1, 0.5)
curve = [score(generate(a, np.random.default_rng(SEED)), set())[1, 0] for a in averages]

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), layout="constrained")
titles = ["flat links", "+ employment node", "+ dates", "+ part of", "+ kinds of roles"]
for ax, s, title in zip(axes.flat, scores, titles):
    ax.bar(np.arange(1, 6) - 0.18, s[:, 0], 0.34, color="C1", label="precision")
    ax.bar(np.arange(1, 6) + 0.18, s[:, 1], 0.34, color="C6", label="recall")
    ax.set(title=title, ylim=(0, 1.05), xticks=range(1, 6), xticklabels=[f"Q{i}" for i in range(1, 6)])
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
ax = axes[1, 2]
ax.plot(averages, curve, "C1o-", label="flat model, Q2")
ax.plot(averages, 1 / averages, "k--", lw=1, label="1/k (k equal jobs, all different)")
ax.set(title="invented combinations grow with k", xlabel="jobs per person k", ylabel="precision",
       ylim=(0, 1.05))
ax.legend()

for i, q in enumerate(QUESTIONS):
    print(f"Q{i + 1} {q:<40} flat model: precision {scores[0][i, 0]:.0%}, recall {scores[0][i, 1]:.0%}")
print(f"jobs per person (generated)   {np.mean([len(j) for j in people]):.2f}")
print(f"smallest model for Q{IN_SCOPE}: 5 basic terms + {', '.join(sorted(smallest)) or 'nothing'}")
plt.show()
