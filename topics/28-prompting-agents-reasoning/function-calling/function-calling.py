"""Function calling with structured outputs: a schema that blocks forbidden tokens.

The "language model" is a small list of complete answers with weights, cut into tokens. Before every
token, an automaton made from the schema checks which tokens can still lead to a valid call.
"""
import re

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
REQUEST = "refund"     # refund, weather, missing (the user forgot to name a city)
TEMPERATURE = 1.0
CITY_MAY_BE_NULL = False
SEED = 4

# each field: name, type, allowed values, what the model might write (with weights), the right value
REQUESTS = {
    "refund": [("order_id", "integer", [], {'4417': 88, '"4417"': 10, '4471': 2}, '4417'),
               ("reason", "enum", ['"damaged"', '"late"', '"wrong_item"', '"other"'],
                {'"broken"': 46, '"damaged"': 24, '"damaged box"': 9, '"other"': 15, '"wrong_item"': 6},
                '"damaged"'),
               ("notify", "enum", ['true', 'false'], {'true': 90, '"yes"': 7, 'false': 3}, 'true')],
    "weather": [("city", "string", [], {'"Oslo"': 95, '"Bergen"': 5}, '"Oslo"'),
                ("unit", "enum", ['"celsius"', '"fahrenheit"'],
                 {'"celsius"': 78, '"Celsius"': 10, '"C"': 8, '"fahrenheit"': 4}, '"celsius"'),
                ("day", "integer", [], {'5': 86, '"5"': 9, 'five': 3, '6': 2}, '5')],
    "missing": [("city", "string", [], {'null': 70, '"London"': 12, '"unknown"': 10, '"your city"': 8},
                 'null'),
                ("day", "enum", ['"today"', '"tomorrow"'],
                 {'"tomorrow"': 93, '"Tomorrow"': 5, '"today"': 2}, '"tomorrow"')],
}
FIELDS = REQUESTS[REQUEST]
START = {"": 80, "Sure! ": 12, "```json\n": 8}
STOP = {"}": 93, ",}": 4, "} Hope this helps!": 3}
WORDS = ('{" ":" ": "," ", ," "} ,} city unit day order _id reason notify Os lo Ber gen Lon don un known '
         'your cel Cel sius fahren heit five null true false yes bro ken dam aged late wrong _item other to '
         'To morrow Sure ``` json Hope 44 17 71').split() + [" city", " box", "! ", " this", " helps"]
LONGEST_FIRST = sorted(WORDS, key=len, reverse=True)
END = "(end)"


def tokenize(text):
    tokens = []
    while text:
        tokens.append(next((w for w in LONGEST_FIRST if text.startswith(w)), text[0]))
        text = text[len(tokens[-1]):]
    return tokens


def status(text, pieces):
    """Can this beginning still become a valid call? 2 = it is one, 1 = yes, 0 = dead end."""
    if not pieces or not text:
        return 2 if not pieces and not text else int(bool(pieces))
    kind, values = pieces[0]
    best = 0
    if kind == "string":
        best = int(bool(re.fullmatch(r'"[^"]{0,24}', text)))
        if m := re.match(r'"[^"]{1,24}"', text):
            best = status(text[m.end():], pieces[1:])
    elif kind == "integer" and (m := re.match(r"[1-9]\d{0,5}", text)):
        best = 1 if m.end() == len(text) else status(text[m.end():], pieces[1:])
    for v in values:
        if text.startswith(v):
            best = max(best, status(text[len(v):], pieces[1:]))
        elif v.startswith(text):
            best = max(best, 1)
    return best


schema = []
for i, (name, kind, allowed, _, _) in enumerate(FIELDS):
    schema.append(("literal", [("," if i else "{") + f'"{name}":']))
    schema.append((kind, allowed + (["null"] if name == "city" and CITY_MAY_BE_NULL else [])))
schema.append(("literal", ["}"]))


# --- the model: all answers, stored as a tree of tokens -------------------
def new_node(text):
    return {"text": text, "weight": 0.0, "next": {}}


answers = {start + "{": w for start, w in START.items()}
for i, (name, _, _, says, _) in enumerate(FIELDS):
    comma = "," if i else ""
    answers = {a + f'{comma}"{name}":{v}': w * q for a, w in answers.items() for v, q in says.items()}
answers = {a + stop: w * q for a, w in answers.items() for stop, q in STOP.items()}
right = "{" + ",".join(f'"{f[0]}":{f[4]}' for f in FIELDS) + "}"

root = new_node("")
for answer, weight in answers.items():
    tokens = tokenize(answer)
    ways = [(tokens, weight)]
    if '":"' in tokens and tokens[tokens.index('":"') - 1] == "city":   # 2%: ": and " as two tokens
        i = tokens.index('":"')
        ways = [(tokens, 0.98 * weight), (tokens[:i] + ['":', '"'] + tokens[i + 1:], 0.02 * weight)]
    for tokens, w in ways:
        node = root
        for t in tokens + [END]:
            node = node["next"].setdefault(t, new_node(node["text"] + (t if t != END else "")))
            node["weight"] += w


def choices(node):
    """Next tokens, the model's probabilities, and which tokens the schema allows."""
    tokens, children = list(node["next"]), list(node["next"].values())
    p = np.array([c["weight"] for c in children]) ** (1 / TEMPERATURE)
    ok = np.array([status(c["text"], schema) >= (2 if t == END else 1) for t, c in zip(tokens, children)])
    return tokens, children, p / p.sum(), ok


def outcomes(node, enforce):
    """Exact chances of: valid and right, valid but wrong, not valid."""
    total = np.zeros(3)
    tokens, children, p, ok = choices(node)
    if enforce:
        p = p * ok / (p * ok).sum()
    for t, child, q, fine in zip(tokens, children, p, ok):
        if q > 0:
            if t == END:
                total[2 if not fine else 0 if child["text"] == right else 1] += q
            else:
                total += q * outcomes(child, enforce)
    return total


# --- compute ------------------------------------------------------------
free, forced = outcomes(root, False), outcomes(root, True)
valid = free[0] + free[1]
in_three = 1 - (1 - valid) ** 3
rows = {"prompt only": free,
        "prompt, 2 retries": np.r_[free[:2] / valid * in_three, 1 - in_three],
        "retry until valid": np.r_[free[:2] / valid, 0],
        "schema enforced": forced}

rng = np.random.default_rng(SEED)
node, written, worst = root, [], (0, None)
while not written or written[-1] != END:          # write one call with the schema enforced
    tokens, children, p, ok = choices(node)
    blocked = p[~ok].sum()
    if blocked > worst[0]:
        worst = (blocked, node)                   # the place where the schema interferes most
    i = rng.choice(len(p), p=p * ok / (p * ok).sum())
    written.append(tokens[i])
    node = children[i]

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6.5), layout="constrained")
tokens, _, p, ok = choices(worst[1])
y = np.arange(len(p))
top.barh(y - 0.2, p, 0.38, color="0.7", label="what the model wants")
top.barh(y + 0.2, p * ok / (p * ok).sum(), 0.38, color="C0", label="after the schema")
for yi, pi, fine in zip(y, p, ok):
    if not fine:
        top.text(pi + 0.01, yi - 0.2, "blocked", color="C7", va="center")
top.set(yticks=y, yticklabels=tokens, ylim=(len(p) - 0.5, -0.5), xlim=(0, 1.02), xlabel="probability",
        title="next token after  " + worst[1]["text"])
top.legend(loc="lower right")
left = np.zeros(len(rows))
outcome_names = [("valid and right", "C2"), ("valid but wrong", "C3"), ("not valid", "C7")]
for j, (label, color) in enumerate(outcome_names):
    width = np.array([r[j] for r in rows.values()])
    bars = bottom.barh(list(rows), width, left=left, color=color, label=label)
    numbers = [f"{w:.0%}" if w > 0.06 else "" for w in width]
    bottom.bar_label(bars, numbers, label_type="center", color="white")
    left += width
bottom.set(xlim=(0, 1), ylim=(3.5, -0.5), xlabel="share of all answers")
bottom.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=3)

print(f"{len(answers)} possible answers; the right one: {right}")
print("one call with the schema:", " | ".join(written))
for name, r in rows.items():
    print(f"{name:<18} right {r[0]:6.1%}   valid but wrong {r[1]:6.1%}   not valid {r[2]:6.1%}")
print(f"blocked at the worst token: {worst[0]:.0%}")
plt.show()
