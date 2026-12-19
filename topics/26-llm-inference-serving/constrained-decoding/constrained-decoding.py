"""Constrained / structured decoding.

Turns a pattern into a machine, blocks every token that would break the pattern,
and compares the result with what the model prefers among all valid outputs.
"""
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np

# --- patterns: small trees built from five node types -------------------
NOTHING, DONE = ("nothing",), ("done",)      # "no text matches" and "the empty text matches"


def chars(allowed):
    return ("chars", frozenset(allowed))


def seq(*parts):
    parts = [p if isinstance(p, tuple) else seq(*map(chars, p)) for p in parts]      # text -> its characters
    result = DONE
    for part in reversed(parts):
        result = NOTHING if NOTHING in (part, result) else result if part == DONE else ("seq", part, result)
    return result


def either(*options):
    options = frozenset(o if isinstance(o, tuple) else seq(o) for o in options) - {NOTHING}
    return NOTHING if not options else next(iter(options)) if len(options) == 1 else ("either", options)


def many(part):      # one or more times
    return seq(part, ("star", part))


DIGIT = chars("0123456789")
UPPER, LOWER = chars("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), chars("abcdefghijklmnopqrstuvwxyz")

# --- knobs (same as on the page) ---------------------------------------
QUESTION = "yes/no"          # yes/no, date, json
FOLLOWS_FORMAT = 0.0         # 0 to 1: how much the model writes in the right format by itself
PATTERN = None               # None = the question's own pattern, or e.g. either("Yes", "No", "Not sure")

QUESTIONS = {                # pattern, natural replies with weights, replies in the right format
    "yes/no": (either("Yes", "Not sure"),
               {"No, it was not.": .42, "No": .3, "Yes": .2, "Yes, on Monday.": .075, "Not sure": .005},
               {"Yes": .3, "No": .65, "Not sure": .05}),
    "date": (seq("20", DIGIT, DIGIT, "-", chars("01"), DIGIT, "-", chars("0123"), DIGIT),
             {"March 5, 2024": .4, "05/03/2024": .2, "On March 5.": .15, "It landed on March 5, 2024.": .15,
              "2024-03-05": .07, "2024-05-03": .03}, {"2024-03-05": .7, "2024-05-03": .3}),
    "json": (seq('{"name": "', UPPER, many(LOWER), '", "age": ', many(DIGIT), "}"),
             {'{"name": "Ada", "age": null}': .55, "Her age is not given.": .3,
              '{"name": "Ada", "job": "engineer"}': .1, '{"name": "Ada", "age": 30}': .03,
              '{"name": "Ada", "age": 25}': .02},
             {'{"name": "Ada", "age": 30}': .6, '{"name": "Ada", "age": 25}': .4}),
}
PIECES = ["Yes", "No", "Not", " sure", ", ", "it ", " was", " not", " on", "Mon", "day", "March", " 5", "20",
          "24", "2024", "05", "03", "-0", "On", "It", " landed", "Sure", "! ", '{"', "name", '": ', '"Ada"',
          '", "', "age",
          "job", "Ada", " is", " not", " given", "Her", " age", "engineer", "null", "30", "25", '"}']
END = "[end]"
VOCAB = list(dict.fromkeys(PIECES + [chr(c) for c in range(32, 127)])) + [END]


# --- the machine: the state is simply "the pattern that is still left" --
def can_stop(p):
    return p == DONE or p[0] == "star" or (p[0] == "seq" and can_stop(p[1]) and can_stop(p[2])) \
        or (p[0] == "either" and any(map(can_stop, p[1])))


@lru_cache(None)
def after(p, c):
    """What is left of pattern p after reading character c (its "derivative", Brzozowski 1964)."""
    if p[0] == "chars":
        return DONE if c in p[1] else NOTHING
    if p[0] == "seq":
        rest = seq(after(p[1], c), p[2])
        return either(rest, after(p[2], c)) if can_stop(p[1]) else rest
    if p[0] == "either":
        return either(*(after(q, c) for q in p[1]))
    return seq(after(p[1], c), p) if p[0] == "star" else NOTHING


@lru_cache(None)
def after_token(state, token):
    for c in token:
        state = after(state, c)
    return state


def allowed(state, token):
    return can_stop(state) if token == END else after_token(state, token) != NOTHING


# --- toy language model: remembered replies, plus 3% noise --------------
def next_piece(reply, i):
    return max((v for v in VOCAB[:-1] if reply.startswith(v, i)), key=len, default=END)


@lru_cache(None)
def next_token_probabilities(text):
    weights = np.zeros(len(VOCAB))
    for reply, w in replies.items():
        if reply.startswith(text):
            weights[VOCAB.index(next_piece(reply, len(text)))] += w
    if not weights.sum():            # pushed off every reply: continue from places with a similar ending
        for reply, w in replies.items():
            for i in range(1, len(reply) + 1):
                m = 0
                while m < min(6, i, len(text)) and reply[i - 1 - m] == text[-1 - m]:
                    m += 1
                if m:
                    weights[VOCAB.index(next_piece(reply, i))] += w * 8.0**m
    noise = np.full(len(VOCAB), 1 / len(VOCAB))
    return 0.97 * weights / weights.sum() + 0.03 * noise if weights.sum() else noise


def follow(text, state, p_mask, p_model):
    """Walk through all valid texts; skip branches that are negligible under both distributions."""
    p = next_token_probabilities(text)
    mask = np.array([allowed(state, v) for v in VOCAB])
    Z = p[mask].sum()                # share of probability that the model puts on allowed tokens
    for i in np.flatnonzero(mask):
        a, b = p_mask * p[i] / Z, p_model * p[i]
        if a < 2e-3 and b < 2e-5:
            continue
        if VOCAB[i] == END:
            found.setdefault(text, np.zeros(2))
            found[text] += a, b
        elif len(text) < 60:
            follow(text + VOCAB[i], after_token(state, VOCAB[i]), a, b)


# --- compute ------------------------------------------------------------
pattern, natural, formatted = QUESTIONS[QUESTION]
pattern = PATTERN or pattern
replies = {r: (1 - FOLLOWS_FORMAT) * natural.get(r, 0) + FOLLOWS_FORMAT * formatted.get(r, 0)
           for r in {**natural, **formatted}}
replies = {r: w for r, w in replies.items() if w > 0}
found = {}                           # text -> [probability with the mask, probability under the free model]
follow("", pattern, 1.0, 1.0)
valid_without_mask = sum(b for _, b in found.values())
table = np.array(list(found.values())) / np.sum(list(found.values()), axis=0)
order = np.argsort(-table.sum(1))[:5]

# the most likely path under the mask, and how much the model agrees at every step
text, state, path = "", pattern, []
while (not path or path[-1][0] != END) and len(path) < 30:
    p = next_token_probabilities(text) * [allowed(state, v) for v in VOCAB]
    token = VOCAB[p.argmax()]
    path.append((token, p.sum(), sum(allowed(state, v) for v in VOCAB)))
    if token != END:
        text, state = text + token, after_token(state, token)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), layout="constrained")
tokens, shares, counts = zip(*path)
bars = top.bar(range(len(path)), shares, color=["C2" if z > 0.5 else "C7" for z in shares])
top.bar_label(bars, [f"{n} allowed" for n in counts], fontsize=8)
top.set_xticks(range(len(path)), [t.replace(" ", "␣") for t in tokens])
top.set(title="most likely path under the mask: share of the model's probability on allowed tokens (Z)",
        ylabel="allowed share Z", ylim=(0, 1.1))

names = [list(found)[i] for i in order]
y = np.arange(len(names))
bottom.barh(y - 0.2, table[order, 0], 0.38, label="decoding with the mask")
bottom.barh(y + 0.2, table[order, 1], 0.38, label="what the model prefers among valid outputs")
bottom.set_yticks(y, names)
bottom.invert_yaxis()
bottom.set(title="answers", xlabel="share of outputs", xlim=(0, 1))
bottom.legend(loc="lower right")

print(f"valid without any mask   {valid_without_mask:.2%}")
print(f"distortion               {abs(table[:, 0] - table[:, 1]).sum() / 2:.0%} of the outputs differ")
for name, i in zip(names, order):
    print(f"{name:<32} mask {table[i, 0]:6.1%}   model {table[i, 1]:6.1%}")
plt.show()
