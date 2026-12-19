"""Test-time compute: sampling many answers instead of training a bigger model.

Simulates a model that answers one question N times and compares three ways to
pick the final answer: an oracle, a majority vote, and an imperfect verifier.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
P = 0.3            # chance that one sample is correct
Q = 0.2            # chance of the attractive wrong answer
DISTRACTORS = 10   # other wrong answers, equally likely
VERIFIER = 1.2     # verifier quality d': how much higher correct answers score on average
TRIALS = 4000      # simulated questions per curve (the page uses 800)
SEED = 1

NS = 2 ** np.arange(9)   # 1, 2, 4, ..., 256 samples per question
rng = np.random.default_rng(SEED)

# --- answer 0 = correct, 1 = attractive mistake, 2... = other distractors ---
q = min(Q, 1 - P)
probs = np.r_[P, q, np.full(DISTRACTORS, (1 - P - q) / DISTRACTORS)]
probs = np.maximum(probs, 0) / np.maximum(probs, 0).sum()


def count_votes(answers):
    """Votes per option, one row per question."""
    return np.stack([(answers == option).sum(axis=1) for option in range(len(probs))], axis=1)


def majority_vote(answers):
    """Most common answer; a tiny random number breaks ties fairly."""
    votes = count_votes(answers)
    return (votes + rng.uniform(0, 1e-3, votes.shape)).argmax(axis=1)


def best_of_n(answers, scores):
    """The answer whose sample got the highest verifier score."""
    return np.take_along_axis(answers, scores.argmax(axis=1)[:, None], axis=1)[:, 0]


# --- simulate -----------------------------------------------------------
answers = rng.choice(len(probs), size=(TRIALS, NS[-1]), p=probs)
scores = rng.normal(size=answers.shape) + VERIFIER * (answers == 0)

pass_at_n = 1 - (1 - P) ** NS            # exact: at least one sample is right
vote = np.array([(majority_vote(answers[:, :n]) == 0).mean() for n in NS])
best = np.array([(best_of_n(answers[:, :n], scores[:, :n]) == 0).mean() for n in NS])

one_question = count_votes(rng.choice(len(probs), size=(1, 32), p=probs))[0]

# --- draw ---------------------------------------------------------------
fig, (ax, bottom) = plt.subplots(2, 1, figsize=(8, 7), height_ratios=[1.7, 1], layout="constrained")
ax.plot(NS, pass_at_n, "o-", color="C2", label="pass@N (oracle checks every sample)")
ax.plot(NS, vote, "o-", color="C0", label="majority vote")
ax.plot(NS, best, "o-", color="C1", label=f"best-of-N, verifier d' = {VERIFIER}")
ax.axhline(P, color="0.5", ls=":", label="single sample = p")
ax.set_xscale("log", base=2)
ax.set_xticks(NS, NS)
ax.set(title=f"accuracy with N samples (p = {P}, q = {Q})", xlabel="samples N", ylabel="accuracy",
       ylim=(0, 1.03))
ax.legend()

bottom.bar(0, one_question[0], 0.75, color="C2", label="correct answer")
bottom.bar(1, one_question[1], 0.75, color="C7", label="attractive mistake")
bottom.bar(range(2, len(probs)), one_question[2:], 0.75, color="0.75", label="other distractors")
bottom.set_xticks([])
bottom.legend(loc="upper right", ncols=3)
outcome = "right" if one_question.argmax() == 0 else "wrong"
bottom.set(title=f"32 votes for one question: the majority is {outcome}", ylabel="votes",
           ylim=(0, 1.25 * one_question.max()))
bottom.grid(False, axis="x")

i32 = list(NS).index(32)
rival = probs[1:].max()                   # the most likely single wrong answer
verdict = "yes (p beats every wrong answer)" if P > rival else "no: locks in the most common mistake"
print(f"pass@32         {pass_at_n[i32]:.1%}")
print(f"vote@32         {vote[i32]:.1%}")
print(f"best-of-32      {best[i32]:.1%}")
print(f"voting works?   {verdict}")
for name, curve in [("pass@N", pass_at_n), ("vote", vote), ("best-of-N", best)]:
    print(f"{name:<10} N = 1, 2, 4, ... 256:  " + "  ".join(f"{v:.2f}" for v in curve))
plt.show()
