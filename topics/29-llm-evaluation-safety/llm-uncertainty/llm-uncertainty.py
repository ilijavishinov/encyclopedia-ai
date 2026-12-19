"""Uncertainty for LLMs: semantic entropy.

Simulates a model that answers 300 questions several times each, and compares two
warning signals for wrong answers: entropy over strings and entropy over meanings.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
N = 10               # sampled answers per question
MAX_PHRASINGS = 5    # up to this many wordings of the same meaning
TEMPERATURE = 1.0
MISCONCEPTIONS = 0.1  # share of questions with a confidently wrong belief
QUESTIONS = 300
MEANINGS = 5         # meaning 0 ("A") is correct, the others are wrong
SEED = 2
rng = np.random.default_rng(SEED)


def make_logits():
    """Score of each meaning for each question. The model 'knows' about 60% of the answers."""
    logits = rng.normal(0, 0.8, (QUESTIONS, MEANINGS))
    knows = rng.random(QUESTIONS) < 0.6
    logits[knows, 0] = rng.normal(4.5, 1, knows.sum())
    believes_wrong = rng.random(QUESTIONS) < MISCONCEPTIONS
    favourite = rng.integers(1, MEANINGS, QUESTIONS)
    top = logits.max(axis=1)
    logits[believes_wrong, favourite[believes_wrong]] = top[believes_wrong] + 3.5
    return logits


def sample_rows(probs):
    """N draws from each row of a table of probabilities (inverse of the cumulative sum)."""
    u = rng.random((len(probs), N, 1))
    return np.minimum((u > probs.cumsum(axis=1)[:, None, :]).sum(axis=2), probs.shape[1] - 1)


def entropy(labels, n_labels):
    """Entropy (nats) of the labels in each row, from their observed shares."""
    share = (labels[:, :, None] == np.arange(n_labels)).mean(axis=1)
    return (share * np.log(1 / np.where(share > 0, share, 1))).sum(axis=1)    # empty labels add 0


def roc(score, wrong):
    """False-alarm rate and hit rate when flagging every answer with score >= threshold."""
    thresholds = np.unique(score.round(9))[::-1]
    flagged = score.round(9)[None, :] >= thresholds[:, None]
    false_alarms = np.r_[0, flagged[:, ~wrong].mean(axis=1)]
    caught = np.r_[0, flagged[:, wrong].mean(axis=1)]
    return false_alarms, caught, np.trapezoid(caught, false_alarms)


# --- simulate the sampled answers ---------------------------------------
logits = make_logits()
wrong = logits.argmax(axis=1) != 0          # is the greedy (temperature 0) answer wrong?
z = logits / TEMPERATURE
p_meaning = np.exp(z - z.max(axis=1, keepdims=True))
p_meaning /= p_meaning.sum(axis=1, keepdims=True)
meaning = sample_rows(p_meaning)

# each question has 1..MAX_PHRASINGS wordings per meaning; wording j is used with weight 1/sqrt(j)
n_wordings = rng.integers(1, MAX_PHRASINGS + 1, QUESTIONS)
j = np.arange(1, MAX_PHRASINGS + 1)
p_wording = np.where(j <= n_wordings[:, None], 1 / np.sqrt(j), 0)
wording = sample_rows(p_wording / p_wording.sum(axis=1, keepdims=True))
string = meaning * MAX_PHRASINGS + wording  # one id per distinct string

h_string = entropy(string, MEANINGS * MAX_PHRASINGS)
h_meaning = entropy(meaning, MEANINGS)      # semantic entropy: wordings are merged first
curves = {"string-level entropy": roc(h_string, wrong), "semantic entropy": roc(h_meaning, wrong)}

# an example: a right answer that string-level entropy calls uncertain
example = np.argmax(np.where(wrong, -1, h_string - h_meaning))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["bars", "bars"], ["scatter", "roc"]], figsize=(9, 6.5), height_ratios=[1, 2.4],
                             layout="constrained")
for y, ids, per_meaning in [(1, string[example], MAX_PHRASINGS), (0, meaning[example], 1)]:
    left = 0
    for label, count in zip(*np.unique(ids, return_counts=True)):
        m = label // per_meaning
        ax["bars"].barh(y, count, left=left, color=["C2", "C1", "C3", "C4", "C6"][m], edgecolor="white", lw=2)
        name = "ABCDE"[m] + (str(label % per_meaning + 1) if y else f" ×{count}")
        ax["bars"].text(left + count / 2, y, name, ha="center", va="center", color="white", weight="bold")
        left += count
ax["bars"].set(yticks=[0, 1], yticklabels=["meanings", "strings"], xlim=(0, N), xlabel="sampled answers")
ax["bars"].set_title(f"one question answered right (A): string entropy {h_string[example]:.2f}, "
                     f"semantic entropy {h_meaning[example]:.2f} nats")
ax["bars"].grid(False)

jitter = rng.uniform(-0.035, 0.035, (2, QUESTIONS))   # many questions share the same values
for is_wrong, color in [(False, "C2"), (True, "C7")]:
    k = wrong == is_wrong
    ax["scatter"].scatter((h_meaning + jitter[0])[k], (h_string + jitter[1])[k], s=14, alpha=0.7, color=color,
                          label="answered wrong" if is_wrong else "answered right")
ax["scatter"].plot([0, np.log(N)], [0, np.log(N)], color="0.6", ls="--", label="y = x")
ax["scatter"].set(title="merging wordings lowers entropy", xlabel="semantic entropy (nats)",
                  ylabel="string-level entropy (nats)")
ax["scatter"].legend(loc="lower right")
for (name, (x, y, area)), color in zip(curves.items(), ["C1", "C0"]):
    ax["roc"].plot(x, y, color=color, label=f"{name} (AUROC {area:.2f})")
ax["roc"].plot([0, 1], [0, 1], color="0.6", ls="--", label="chance")
ax["roc"].set(title="catching wrong answers", xlabel="right answers flagged", ylabel="wrong answers caught")
ax["roc"].legend(loc="lower right")

print(f"greedy accuracy            {1 - wrong.mean():.1%}")
for name, (_, _, area) in curves.items():
    print(f"AUROC {name:<21}{area:.3f}")
print(f"wrong answers with SE = 0  {(h_meaning[wrong] < 1e-9).mean():.0%}  "
      "(consistent, so sampling cannot flag them)")
plt.show()
