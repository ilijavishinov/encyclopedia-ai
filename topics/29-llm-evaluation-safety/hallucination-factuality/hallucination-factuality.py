"""Hallucination and factuality: FActScore and SelfCheckGPT on a toy model.

A simulated language model knows facts about often-mentioned people and guesses the rest.
Scores its facts against the truth and tests whether sample disagreement reveals the guesses.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
KNOWLEDGE = 2.5       # log10 of the mentions needed to know a fact (0.5 to 4.5; higher = weaker model)
N = 5                 # extra samples for SelfCheck (1 to 10)
GUESS_SPREAD = 8      # plausible values among which an unknown fact is guessed (2 to 20)
ABSTAIN_BELOW = 0.0   # say "I don't know" if a smaller share of the samples agrees (0 to 1)
PEOPLE = 300
FACTS = 6             # facts asked per person
SLIP = 0.03           # even a known fact comes out wrong this often
SEED = 6

rng = np.random.default_rng(SEED)


def simulate():
    """Answers as integers; 0 is the true value, 1 ... GUESS_SPREAD-1 are plausible wrong ones."""
    popularity = np.repeat(rng.uniform(0, 5, PEOPLE), FACTS)      # log10(mentions in training data)
    knows = rng.random(len(popularity)) < 1 / (1 + np.exp(-1.8 * (popularity - KNOWLEDGE)))
    shape = (len(popularity), N + 1)                              # main answer + N extra samples
    slips = np.where(rng.random(shape) < SLIP, rng.integers(1, GUESS_SPREAD, shape), 0)
    guesses = rng.integers(0, GUESS_SPREAD, shape)
    answers = np.where(knows[:, None], slips, guesses)
    return popularity, knows, answers[:, 0], answers[:, 1:]


def roc_curve(suspicion, is_wrong):
    """Flag facts from the most to the least suspicious; how many errors and false alarms?"""
    levels = np.unique(suspicion)[::-1]
    caught = [np.mean(suspicion[is_wrong] >= t) for t in levels]
    false_alarms = [np.mean(suspicion[~is_wrong] >= t) for t in levels]
    x, y = np.r_[0, false_alarms], np.r_[0, caught]
    return x, y, np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2)        # area by the trapezoid rule


# --- compute ------------------------------------------------------------
popularity, knows, answer, samples = simulate()
wrong = answer != 0
agreement = (samples == answer[:, None]).mean(1)                  # SelfCheckGPT: hall = 1 - agreement
stated = agreement >= ABSTAIN_BELOW

right_stated, wrong_stated = np.sum(stated & ~wrong), np.sum(stated & wrong)
factscore = right_stated / max(1, stated.sum())                   # a precision: only stated facts count
accuracy = right_stated / len(answer)                             # abstaining counts as wrong
penalized = (right_stated - wrong_stated) / len(answer)           # +1 right, -1 wrong, 0 abstain
false_alarms, caught, auc = roc_curve(1 - agreement, wrong)

group = popularity.astype(int)                                    # 0: 1-10 mentions ... 4: 10k-100k
share_right = np.array([np.mean((stated & ~wrong)[group == g]) for g in range(5)])
share_wrong = np.array([np.mean((stated & wrong)[group == g]) for g in range(5)])
any_stated = share_right + share_wrong > 0
by_group = np.full(5, np.nan)
by_group[any_stated] = share_right[any_stated] / (share_right + share_wrong)[any_stated]

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5), width_ratios=[1.25, 1], layout="constrained")
x = np.arange(5)
left.bar(x, share_right, 0.72, color="C2", label="stated and correct")
left.bar(x, share_wrong, 0.72, bottom=share_right, color="C7", label="stated and wrong (hallucination)")
left.bar(x, 1 - share_right - share_wrong, 0.72, bottom=share_right + share_wrong, color="0.82", label="abstained")
left.plot(x, by_group, "ko-", lw=2, ms=6, label="FActScore (precision of the stated facts)")
left.set_xticks(x, ["1–10", "10–100", "100–1k", "1k–10k", "10k–100k"])
left.set(xlabel="how often the person is mentioned in the training data", ylabel="share of facts", ylim=(0, 1))
left.set_title("rarely mentioned people are made up", pad=48)
left.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)

right.plot([0, 1], [0, 1], "0.5", ls="--", lw=1, label="chance")
right.plot(false_alarms, caught, "C0o-", lw=2.2, ms=5, label=f"SelfCheck with {N} extra samples, AUC {auc:.2f}")
right.set(xlabel="false alarm rate (correct facts flagged)", ylabel="hallucinations caught",
          title="flag a fact when few samples agree", xlim=(-0.02, 1.02), ylim=(0, 1.02))
right.legend(loc="lower right")

print(f"{'facts the model truly knows':<40}{knows.mean():.0%}")
print(f"{'facts stated':<40}{stated.mean():.0%} of {len(answer)}")
print(f"{'FActScore':<40}" + (f"{factscore:.1%}" if stated.any() else "nothing stated"))
print(f"{'   rarest / most mentioned people':<40}" + " / ".join("–" if np.isnan(v) else f"{v:.0%}" for v in by_group[[0, 4]]))
print(f"{'accuracy (abstaining counts as wrong)':<40}{accuracy:.1%}")
print(f"{'score with -1 per wrong answer':<40}{penalized:.3f}")
print(f"{'SelfCheck AUC':<40}{auc:.3f}")
plt.show()
