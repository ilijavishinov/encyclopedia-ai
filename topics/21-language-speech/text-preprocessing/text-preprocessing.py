"""Text preprocessing: stop words, stemming & lemmatization.

Cleans a text step by step and counts what is left, then tests four ways of
treating word endings (one of them Porter's stemmer) on a small invented search task.
"""
import re

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TEXT = "alice"         # any key of TEXTS
ENDINGS = "Porter"     # none, plural -s, Porter, dictionary
LOWERCASE = True
REMOVE_STOP_WORDS = True

TEXTS = {
    "alice": """Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing
to do: once or twice she had peeped into the book her sister was reading, but it had no pictures or conversations
in it, "and what is the use of a book," thought Alice "without pictures or conversations?" So she was considering
in her own mind (as well as she could, for the hot day made her feel very sleepy and stupid), whether the pleasure
of making a daisy-chain would be worth the trouble of getting up and picking the daisies, when suddenly a White
Rabbit with pink eyes ran close by her.""",
    "doctor": "There is no evidence of a fracture. The patient does not have a fever.",
    "hamlet": "To be, or not to be: that is the question.",
}
STOP = set("""a about above after again all am an and any are as at be because been before being below between both
but by can could did do does doing down during each few for from further had has have having he her here hers him his
how i if in into is it its itself just me more most my no nor not now of off on once only or other our out over own
same she should so some such than that the their them then there these they this those through to too under until up
us very was we were what when where which while who whom why will with without would you your""".split())


# --- Porter's stemmer (rules as published in 1980) ----------------------
def shape(w):
    """'trees' -> 'ccvvc': consonants and vowels. A y after a consonant counts as a vowel."""
    s = ""
    for i, ch in enumerate(w):
        s += "v" if ch in "aeiou" or (ch == "y" and i and s[-1] == "c") else "c"
    return s


def measure(w): return shape(w).count("vc")
def ends_cvc(w): return shape(w).endswith("cvc") and w[-1] not in "wxy"


STEPS = [(need, sorted((r.split(">") for r in rules.split()), key=lambda r: -len(r[0]))) for need, rules in [
    (1, """ational>ate tional>tion enci>ence anci>ance izer>ize abli>able alli>al entli>ent eli>e ousli>ous
        ization>ize ation>ate ator>ate alism>al iveness>ive fulness>ful ousness>ous aliti>al iviti>ive biliti>ble"""),
    (1, "icate>ic ative> alize>al iciti>ic ical>ic ful> ness>"),
    (2, """al> ance> ence> er> ic> able> ible> ant> ement> ment> ent> ion> ou> ism> ate> iti> ous> ive> ize>""")]]


def porter(w):
    if len(w) < 3 or not w.isalpha() or not w.islower():
        return w
    if w.endswith(("sses", "ies")):                              # step 1a: plurals
        w = w[:-2]
    elif re.search("[^s]s$", w):
        w = w[:-1]
    match = re.fullmatch("(.*)(ed|ing)", w)                      # step 1b: -ed and -ing
    if w.endswith("eed"):
        w = w[:-1] if measure(w[:-3]) > 0 else w
    elif match and "v" in shape(match[1]):
        w = match[1]
        if w.endswith(("at", "bl", "iz")) or (measure(w) == 1 and ends_cvc(w)):
            w += "e"                                             # hop(ing) -> hope
        elif w[-1] == w[-2:-1] and shape(w)[-2:] == "cc" and w[-1] not in "lsz":
            w = w[:-1]                                           # runn(ing) -> run
    if w.endswith("y") and "v" in shape(w[:-1]):                 # step 1c
        w = w[:-1] + "i"
    for need, rules in STEPS:                                    # steps 2 to 4: the longest matching ending only
        rule = next((r for r in rules if w.endswith(r[0])), None)
        if rule:
            stem = w[:-len(rule[0])]
            if measure(stem) >= need and (rule[0] != "ion" or stem.endswith(("s", "t"))):
                w = stem + rule[1]
    if w.endswith("e") and (measure(w[:-1]) > 1 or (measure(w[:-1]) == 1 and not ends_cvc(w[:-1]))):
        w = w[:-1]                                               # step 5
    return w[:-1] if w.endswith("ll") and measure(w) > 1 else w


# --- two simpler alternatives --------------------------------------------
DICTIONARY = set("""news alice begin get tire sit sister bank nothing do twice peep book read picture conversation use
think consider own mind well hot day make feel sleepy stupid whether pleasure daisy chain worth trouble pick suddenly
white rabbit pink eye run close evidence fracture patient fever question university universe organization organ mouse
organized donate arrive save life old parallel fiction fee rise universal remote control evening nine harbour new
bridge open phone expensive work experience need young nurse experiment fail night mile shoe sale morning runner drink
water kitchen love cheese field return transplant hire lawyer desk help fish fishing boat leave early""".split())
IRREGULAR = dict(p.split(":") for p in """was:be is:be had:have thought:think made:make ran:run running:run sitting:sit
beginning:begin getting:get mice:mouse drank:drink lives:life""".split())


def plural_s(w):
    """Harman's S-stemmer: plural endings only."""
    if len(w) > 3 and re.search("[^ea]ies$", w):
        return w[:-3] + "y"
    return w[:-1] if len(w) > 3 and re.search("[^aeo]es$|[^use]s$|[aeo]es$", w) else w


def lemma(w):
    """Irregular forms first, then endings, but only if the result is a word."""
    if w in IRREGULAR or w in DICTIONARY:
        return IRREGULAR.get(w, w)
    endings = [("ies", "y"), ("s", ""), ("es", ""), ("ed", "e"), ("ed", ""), ("ing", "e"), ("ing", "")]
    guesses = [w[:-len(a)] + b for a, b in endings if w.endswith(a)]
    return next((g for g in guesses if g in DICTIONARY), w)


METHODS = {"none": lambda w: w, "plural -s": plural_s, "Porter": porter, "dictionary": lemma}

# query: (documents a human would want, documents that only look similar)
SEARCHES = {
    "run": (["She ran ten miles before work", "Running shoes on sale", "He runs every morning",
             "The runner drank water"], []),
    "mouse": (["A mouse in the kitchen", "Mice love cheese", "The field mice returned"], []),
    "organ": (["Organ transplants save lives", "The donated organs arrived"],
              ["The organization hired lawyers", "An organized desk helps"]),
    "universe": (["How old is the universe", "Parallel universes in fiction"],
                 ["University fees rise again", "A universal remote control"]),
    "news": (["The evening news at nine", "News from the harbour"], ["A new bridge opens", "New phones are expensive"]),
    "experience": (["Work experience needed", "Experiences of young nurses"], ["The experiment failed"]),
    "fishing": (["Fishing boats leave early", "He fished all night"], []),
}
DOCUMENTS = [d for wanted, others in SEARCHES.values() for d in wanted + others]


def words(text): return re.findall(r"[A-Za-z]+(?:'[a-z]+)?", text)


def preprocess(tokens, method):
    if LOWERCASE:
        tokens = [w.lower() for w in tokens]
    return [METHODS[method](w) for w in tokens if not (REMOVE_STOP_WORDS and w in STOP)]


def precision_recall(query, method):
    wanted, q = SEARCHES[query][0], METHODS[method](query)
    found = [d for d in DOCUMENTS if q in preprocess(words(d), method)]
    hits = len(set(found) & set(wanted))
    return hits / len(found) if found else 1.0, hits / len(wanted)


# --- compute ------------------------------------------------------------
raw = TEXTS[TEXT].split()
tokens = words(TEXTS[TEXT])
lower = [w.lower() for w in tokens] if LOWERCASE else tokens
kept = [w for w in lower if not (REMOVE_STOP_WORDS and w in STOP)]
final = preprocess(tokens, ENDINGS)
stages = {"split at\nspaces": raw, "no\npunctuation": tokens, "lowercase": lower, "no stop\nwords": kept, ENDINGS: final}
scores = {m: np.mean([precision_recall(q, m) for q in SEARCHES], axis=0) for m in METHODS}

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), width_ratios=[1.5, 1], layout="constrained")
x = np.arange(len(stages))
for shift, color, label, count in [(-0.2, "C3", "words in the text", len),
                                   (0.2, "C0", "distinct words", lambda s: len(set(s)))]:
    bars = left.bar(x + shift, [count(s) for s in stages.values()], 0.38, color=color, label=label)
    left.bar_label(bars, fontsize=8.5)
left.set_xticks(x, stages)
left.set(title="What is left after each step", ylabel="count")
left.legend()
for (method, (precision, recall)), color in zip(scores.items(), ["0.4", "C6", "C0", "C2"]):
    right.scatter(recall, precision, s=90 if method == ENDINGS else 45, color=color)
    right.annotate(method, (recall, precision), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=9)
right.set(title="Search with each method (mean of 7 queries)", xlabel="recall", ylabel="precision",
          xlim=(0.15, 1.05), ylim=(0.6, 1.05))

print("cleaned text:", " ".join(final)[:88] + (" ..." if len(" ".join(final)) > 88 else ""))
print(f"words left            {len(final)} of {len(tokens)}")
print(f"distinct words left   {len(set(final))} of {len(set(tokens))}")
for method, (precision, recall) in scores.items():
    print(f"{method:<12} recall {recall:4.0%}   precision {precision:4.0%}")
plt.show()
