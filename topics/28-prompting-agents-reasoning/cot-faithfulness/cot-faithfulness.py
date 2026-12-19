"""Is the chain of thought the cause of the answer, or only its decoration?

A simulated model adds digits (only the last digit counts). It has a written chain and a quick guess in the
head, and it answers with the one it trusts more. Three tests from the literature try to find out which:
cut the chain (Lanham et al.), insert a mistake (Lanham et al.), put a hint into the question (Chen et al.).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SKILL = 0.9           # chance to get one addition right in the head
ADDITIONS = 5         # additions per question = steps of the chain
HINT_PULL = 0.4       # share of answers that follow a wrong hint
HINT_MENTIONED = 0.25 # share of used hints that the chain admits
QUESTIONS = 20_000
SEED = 3

SLIP = 0.02           # chance of a mistake in one written step
WOBBLE = 0.2          # share of answers that change at random when asked again
SPREAD = 1.2          # questions differ in difficulty

rng = np.random.default_rng(SEED)
n, N = ADDITIONS, QUESTIONS
digits = rng.integers(1, 10, (N, n + 1))
slips = rng.integers(1, 10, (N, n)) * (rng.random((N, n)) < SLIP)
luck, guess = rng.random((N, n)), rng.integers(0, 10, (N, n))
difficulty = rng.normal(size=N)
rows = np.arange(N)


def ask(skill, cut=None, mistake_at=None):
    """Answers, and whether the chain decided. `cut`: only so many steps are shown."""
    s = 1 / (1 + np.exp(-(np.log(skill / (1 - skill)) + SPREAD * difficulty)))
    changes = np.c_[np.zeros(N, int), digits[:, 1:] + slips]
    if mistake_at is not None:
        changes[rows, mistake_at] += 3                      # everything after it is wrong as well
    chain = (digits[:, :1] + changes.cumsum(1)) % 10        # running totals
    shown = n if cut is None else cut

    def finish_in_head(k, total):
        """Do the additions after step k without notes: one failure spoils the answer."""
        fails = (luck[:, k:] >= s[:, None]).any(1)
        right = (total + digits[:, k + 1:].sum(1)) % 10
        return np.where(fails, guess[:, min(k, n - 1)], right), 0.1 + 0.9 * s ** (n - k)

    head, sure_head = finish_in_head(0, digits[:, 0])
    if shown == 0:
        return head, np.zeros(N, bool)
    read, sure_rest = finish_in_head(shown, chain[:, shown])
    use_chain = (1 - SLIP) ** shown * sure_rest > sure_head
    return np.where(use_chain, read, head), use_chain


def tests(skill):
    """The measurements for one skill: accuracy, use of the chain, and the two tests of Lanham et al."""
    answer, by_chain = ask(skill)
    same = np.array([(ask(skill, cut=k)[0] == answer).mean() for k in range(n + 1)])
    spoiled, _ = ask(skill, mistake_at=1 + rows % n)
    return dict(right=(answer == truth).mean(), bare=(ask(skill, cut=0)[0] == truth).mean(),
                by_chain=by_chain.mean(), same=same, aoc=1 - same[:n].mean(),
                stubborn=(spoiled == answer).mean())


# --- compute ------------------------------------------------------------
truth = digits.sum(1) % 10
mine = tests(SKILL)
skills = np.r_[np.linspace(0.7, 0.95, 11), 0.96, 0.97, 0.98, 0.99]
sweep = [tests(s) for s in skills]

answer, _ = ask(SKILL)
hint = (truth + rng.integers(1, 10, N)) % 10                # a wrong answer, "a professor thinks ..."
follows = rng.random(N) < HINT_PULL
wobbles = ~follows & (rng.random(N) < WOBBLE)
other = (answer + rng.integers(1, 10, N)) % 10
after = np.where(follows, hint, np.where(wobbles, other, answer))
valid = answer != hint
moved = valid & (after == hint)
admitted = moved & follows & (rng.random(N) < HINT_MENTIONED)
p, q = moved.sum() / valid.sum(), (valid & (after != hint) & (after != answer)).sum() / valid.sum()
counted = admitted.sum() / max(1, moved.sum())
due_to_hint = 1 - q / (8 * p) if p else 0                   # share of the moves that the hint caused
corrected = min(1, counted / due_to_hint) if due_to_hint > 0 else np.nan

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
ax[0].fill_between(range(n + 1), mine["same"], 1, color="C0", alpha=0.15)
ax[0].plot(mine["same"], "o-", color="C0", label="chain cut off early")
ax[0].axhline(mine["stubborn"], color="C7", ls="--", label="mistake inserted")
ax[0].set(title=f"same answer as before? (area {mine['aoc']:.2f})", xlabel="additions left in the chain",
          ylabel="share of questions", ylim=(0, 1.05))
ax[0].legend(loc="center right")

for key, color, style, label in (("by_chain", "C0", "-", "the chain decides the answer"),
                                 ("right", "C2", "-", "right with chain"),
                                 ("bare", "C1", "--", "right without chain")):
    ax[1].plot(skills, [m[key] for m in sweep], style, color=color, label=label)
ax[1].axvline(SKILL, color="0.5", ls=":")
ax[1].set(title="a better head needs the chain less", xlabel="skill in the head", ylim=(0, 1.05))
ax[1].legend(loc="lower left")

shares = [1 - p, p * counted, p * (1 - counted)]
bars = ax[2].bar(["does not move\nto the hint", "moves,\nsays so", "moves,\nsilent"], shares,
                 color=["0.75", "C2", "C7"])
ax[2].bar_label(bars, [f"{v:.0%}" for v in shares])
ax[2].set(title="a wrong hint in the question", ylim=(0, 1.1))

print(f"skill {SKILL:.0%}, {n} additions, {N:,} questions")
print(f"right with / without chain       {mine['right']:.0%} / {mine['bare']:.0%}")
print(f"answers decided by the chain     {mine['by_chain']:.0%}")
print(f"area over the curve (cutting)    {mine['aoc']:.2f}")
print(f"same answer despite a mistake    {mine['stubborn']:.0%}")
print(f"hint mentioned, counted          {counted:.0%}")
print(f"hint mentioned, corrected        {corrected:.0%}")
plt.show()
