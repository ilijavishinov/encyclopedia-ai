"""Late interaction (ColBERT): one vector per token and the MaxSim score.

Scores four passages word by word with hand-made word vectors, then measures how a single
vector, pooled vectors and token vectors cope with documents that hold many facts.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
QUESTION = 0        # 0, 1 or 2: which example
PASSAGE = 0         # 0 to 3: which passage to draw
POOL = 4            # vectors kept per document after token pooling: 2, 4, 8, 16
DIM = 32            # numbers per vector in the experiment: 8, 16, 32, 64
SEED = 12

EXAMPLES = [
    ("cheap flights to paris in april", [
        "budget airfares for the french capital start in spring",
        "paris fashion week opens in april with cheap tickets",
        "flights to rome are cheap in winter",
        "the french capital has many old museums"]),
    ("side effects of aspirin for children", [
        "kids given this painkiller may develop a rare liver illness",
        "aspirin lowers the risk of stroke in adults",
        "children learn faster with regular sleep",
        "common side effects of the vaccine are mild fever"]),
    ("who founded the company that makes iphones", [
        "steve jobs started apple in a garage in 1976",
        "the company founded in 1998 makes search software",
        "iphones are sold in every country",
        "a farmer founded the old apple orchard"])]
# what each word means, as a mix of ideas (a real model learns this); words not listed are function words
MEANING = """cheap=low budget=low flights=fly airfares=fly tickets=fly:.6,event:.8 paris=paris,city:.3 capital=paris:.8,city:.6
french=paris:.6,nation:.7 rome=rome,city:.4 april=april spring=april:.85,season:.5 winter=season,winter fashion=fashion week=time
museums=art old=age start=begin opens=begin,event:.4 side=harm:.8 effects=harm illness=harm:.75,sick:.7 develop=harm:.4,begin:.5
fever=sick,harm:.4 mild=small rare=small:.5 liver=organ aspirin=aspirin,drug:.5 painkiller=aspirin:.75,drug:.65 vaccine=drug,vacc
children=child kids=child adults=adult,child:.2 stroke=sick,stroke risk=harm:.5,risk lowers=low:.4,less given=give sleep=sleep
learn=learn faster=speed regular=often common=often founded=found started=found:.85,begin:.4 company=firm
apple=firm:.6,iphone:.6,fruit:.5 makes=make iphones=iphone steve=person,jobs jobs=jobs,person:.4 who=person,ask garage=house
1976=year 1998=year search=search software=tech sold=sell country=nation farmer=person:.6,farm orchard=fruit,farm:.6"""
MEANING = dict(item.split("=") for item in MEANING.split())
rng = np.random.default_rng(31)
idea_vectors = {}


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def idea(name):
    return idea_vectors.setdefault(name, rng.normal(size=160) / np.sqrt(160))


def encode(text):
    """One vector per word: its meaning plus a little of its neighbours' meaning."""
    words = text.split()
    parts = [[p.split(":") for p in MEANING.get(w, f"func:.8,{w}_:.6").split(",")] for w in words]
    own = unit(np.array([sum(float(p[1] if p[1:] else 1) * idea(p[0]) for p in mix) for mix in parts]))
    padded = np.vstack([0 * own[:1], own, 0 * own[:1]])
    return unit(own + 0.22 * (padded[:-2] + padded[2:]))


def maxsim(question, passage):
    """Every question token keeps its best match; the score is the sum."""
    return (question @ passage.T).max(axis=1).sum()


def pool(tokens, size):
    """Token pooling: average the two most similar vectors until only `size` are left."""
    sums = list(tokens)
    while len(sums) > size:
        u = unit(np.array(sums))
        S = u @ u.T - 9 * np.eye(len(u))
        i, j = sorted(np.unravel_index(S.argmax(), S.shape))
        sums[i] = sums[i] + sums.pop(j)
    return unit(np.array(sums))


# --- experiment: 200 documents, each with F unrelated facts, two noisy tokens per fact ---
def accuracy(facts_per_doc, docs=200, questions=40):
    rng = np.random.default_rng(SEED)
    facts = unit(rng.normal(size=(docs, facts_per_doc, DIM)))
    tokens = lambda f: unit(f[..., None, :] + 0.75 / np.sqrt(DIM) * rng.normal(size=(*f.shape[:-1], 2, DIM)))
    documents = tokens(facts).reshape(docs, -1, DIM)
    gold = rng.integers(0, docs, questions)
    asked = tokens(facts[gold, rng.integers(0, facts_per_doc, questions)])
    one = unit(documents.sum(1))
    pooled = [pool(d, POOL) for d in documents]
    hits = [[(one @ unit(q.sum(0))).argmax() == g,
             np.argmax([maxsim(q, d) for d in pooled]) == g,
             np.argmax([maxsim(q, d) for d in documents]) == g] for q, g in zip(asked, gold)]
    return np.mean(hits, axis=0)


FACTS = [1, 2, 4, 8, 16]
curves = np.array([accuracy(f) for f in FACTS])

# --- the worked example -------------------------------------------------
question, passages = EXAMPLES[QUESTION]
q, d = encode(question), [encode(p) for p in passages]
late = np.array([maxsim(q, x) / len(q) for x in d])
single = np.array([unit(q.sum(0)) @ unit(x.sum(0)) for x in d])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["match", "match"], ["bars", "facts"]], figsize=(10, 7.2), layout="constrained")
S = q @ d[PASSAGE].T
ax["match"].imshow(S, vmin=0, vmax=1, aspect="auto")
for i, j in enumerate(S.argmax(1)):
    ax["match"].add_patch(plt.Rectangle((j - 0.48, i - 0.47), 0.96, 0.94, fill=False, ec="C1", lw=2.5))
    ax["match"].text(j, i, f"{S[i, j]:.2f}", ha="center", va="center", color="w" if S[i, j] > 0.45 else "k")
ax["match"].set(xticks=range(len(d[PASSAGE])), xticklabels=passages[PASSAGE].split(),
                yticks=range(len(q)), yticklabels=question.split(),
                title=f"MaxSim: each question word keeps its best match, sum {maxsim(q, d[PASSAGE]):.2f}")
ax["match"].grid(False)
y = np.arange(4)
ax["bars"].barh(y - 0.2, late, 0.36, color="C1", label="late interaction (average)")
ax["bars"].barh(y + 0.2, single, 0.36, color="C0", label="one vector per text")
ax["bars"].set(yticks=y, yticklabels=[f"passage {i + 1}" for i in y], xlim=(0, 1), title="passage 1 is the right answer")
ax["bars"].invert_yaxis()
ax["bars"].legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncols=2)
for column, color, name in [(0, "C0", "one vector per document"), (1, "C2", f"pooled to {POOL} vectors"),
                            (2, "C1", "one vector per token")]:
    ax["facts"].plot(FACTS, curves[:, column], "o-", color=color, label=name)
ax["facts"].set_xscale("log", base=2)
ax["facts"].set(xticks=FACTS, xticklabels=FACTS, ylim=(0, 1.04),
                xlabel="unrelated facts per document", ylabel="right document 1st")
ax["facts"].legend(loc="lower left")

print(f"question            {question}")
print(f"late interaction    passage {late.argmax() + 1} first, average best match {np.round(late, 2)}")
print(f"one vector          passage {single.argmax() + 1} first, cosine {np.round(single, 2)}")
for f, row in zip(FACTS, curves):
    print(f"{f:>2} facts            one vector {row[0]:.0%}, pooled to {POOL} {row[1]:.0%}, all tokens {row[2]:.0%}")
plt.show()
