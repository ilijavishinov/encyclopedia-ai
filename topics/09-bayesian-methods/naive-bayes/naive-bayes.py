"""Naive Bayes: a spam filter that adds up votes.

Counts words in ten spam and ten normal ("ham") messages. Every word of a new message then votes
for spam or ham with its log likelihood ratio, and the votes are simply added.
"""
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MESSAGE = "claim your free lunch with the team today"
ALPHA = 1.0        # smoothing: imaginary occurrences of every word in each class, 0 to 3
PRIOR = 0.5        # P(spam) before reading the message, 0.01 to 0.99

SPAM = ["win money now", "free prize claim now", "cheap pills free shipping", "you won a free cruise",
        "claim your cash prize today", "limited offer win big money", "free money click here",
        "urgent your account prize waiting", "exclusive deal just for you click now",
        "win a free vacation today"]
HAM = ["meeting at noon tomorrow", "can you send the report", "lunch today with the team",
       "the project deadline is friday", "here is the data you asked for", "are we still on for dinner",
       "please review my code today", "notes from the meeting attached", "thanks for the help with the project",
       "let us grab lunch next week"]


def words_of(text):
    return re.findall(r"[a-z']+", text.lower())


def log(x):
    return np.log(x) if x > 0 else -np.inf


# --- training is counting -------------------------------------------------
spam_counts = Counter(w for message in SPAM for w in words_of(message))
ham_counts = Counter(w for message in HAM for w in words_of(message))
vocabulary = set(spam_counts) | set(ham_counts)


def word_probability(word, counts):
    """Smoothed share of this word among all the words of the class."""
    return (counts[word] + ALPHA) / (sum(counts.values()) + ALPHA * len(vocabulary))


def vote(word):
    """Log likelihood ratio: positive = more typical of spam, negative = more typical of ham."""
    return log(word_probability(word, spam_counts)) - log(word_probability(word, ham_counts))


# --- classify: prior log-odds plus one vote per word ------------------------
words = words_of(MESSAGE)
known = [w for w in words if w in vocabulary]      # a word never seen in training says nothing
items = [("prior", np.log(PRIOR / (1 - PRIOR)))] + [(w, vote(w)) for w in known]
for_spam = sum(v for _, v in items if v > 0)
for_ham = -sum(v for _, v in items if v < 0)
if np.isinf(for_spam) and np.isinf(for_ham):       # both classes have probability 0: only without smoothing
    total, answer, verdict = np.nan, "0/0", "undefined: use ALPHA > 0"
else:
    total = for_spam - for_ham
    p_spam = 1 / (1 + np.exp(-total))
    answer, verdict = f"{p_spam:.1%}", "SPAM" if p_spam > 0.5 else "ham"

# --- draw ---------------------------------------------------------------
finite = [abs(v) for _, v in items if np.isfinite(v)]
edge = 1.15 * max(1, *finite)
fig, ax = plt.subplots(figsize=(8, 1.8 + 0.36 * len(items)), layout="constrained")
for row, (word, v) in enumerate(items):
    length = np.clip(v, -edge, edge)               # an infinite vote reaches the edge of the plot
    ax.barh(row, length, 0.64, color="C1" if v > 0 else "C0")
    text = f"{v:+.2f}" if np.isfinite(v) else ("+∞" if v > 0 else "-∞")
    ax.annotate(text, (length, row), xytext=(4 if v > 0 else -4, 0), textcoords="offset points",
                ha="left" if v > 0 else "right", va="center", fontsize=9, color="0.3")
ax.barh(0, 0, color="C1", label="vote for spam")
ax.barh(0, 0, color="C0", label="vote for ham")
ax.axvline(0, color="0.5", lw=1)
ax.set_yticks(range(len(items)), [w for w, _ in items])
ax.set(xlim=(-1.15 * edge, 1.15 * edge), xlabel="log likelihood ratio   (← ham · spam →)",
       title=f'"{MESSAGE}":  P(spam) = {answer}')
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
fig.legend(loc="outside lower center", ncols=2)

print(f"training words      {sum(spam_counts.values())} spam, {sum(ham_counts.values())} ham, "
      f"{len(vocabulary)} different")
print(f"known words         {len(known)} / {len(words)}")
for word, v in items:
    print(f"  {word:<17} {v:+.3f}")
print(f"total log-odds      {total:.2f}")
print(f"P(spam | message)   {answer}")
print(f"verdict             {verdict}")
plt.show()
