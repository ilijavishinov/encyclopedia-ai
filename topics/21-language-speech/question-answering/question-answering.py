"""Question answering & reading comprehension.

A small extractive reader: every word gets a start score and an end score, the best allowed pair
is the answer. Trained on five texts with their questions, tested on the sixth.
"""
import re

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TEXT = "Apollo 11"      # Marie Curie, Eiffel Tower, Apollo 11, Penicillin, Mount Everest, Octopus
QUESTION = "Who stayed in orbit around the Moon?"     # one from the list below, or your own
MISLEADING = False      # add the misleading sentence (questions from the list only)
MAX_LENGTH = 6          # longest answer allowed, in words
THRESHOLD = 0.0         # the best piece must beat "no answer" by this much

# text, then one line per question: question | answer | misleading sentence. No answer: question alone
DATA = {
    "Marie Curie": ("""
    Marie Curie was born in Warsaw in 1867. She moved to Paris in 1891 and studied physics at the Sorbonne. With
    her husband Pierre she discovered polonium and radium in 1898. She won the Nobel Prize in Physics in 1903
    and the Nobel Prize in Chemistry in 1911. During the First World War she built mobile X-ray units for field
    hospitals. She died in France in 1934.""", """
    When did she win the Nobel Prize in Chemistry?|1911|Her daughter won the Nobel Prize in Chemistry in 1935.
    Where was Marie Curie born?|Warsaw|The teacher of Marie Curie was born in Lisbon.
    What did she discover with her husband?|polonium and radium|In a novel she discovered two comets with her husband.
    When did she move to Paris?|1891|Her teacher moved to Paris in 1920.
    What did she study at the Sorbonne?|physics|Her teacher studied music at the Sorbonne.
    Who built the Sorbonne?
    How many children did she have?"""),
    "Eiffel Tower": ("""
    The Eiffel Tower stands on the Champ de Mars in Paris. It was built by the company of Gustave Eiffel for the
    World's Fair of 1889. The tower is 330 metres tall and has three levels for visitors. Workers joined 18,038
    iron parts with about 2.5 million rivets. It was the tallest structure in the world until the Chrysler
    Building opened in 1930.""", """
    How tall is the tower?|330 metres|The copy of the tower in Norrin is 95 metres tall.
    When did the Chrysler Building open?|1930|The cinema behind the Chrysler Building opened in 1975.
    Where does the Eiffel Tower stand?|Champ de Mars|A copy of the Eiffel Tower stands on the Harbour Square.
    How many iron parts did the workers join?|18,038|For a copy the workers joined 450 iron parts.
    For what event was it built?|World's Fair of 1889|A copy was built for the Summer Games of 1960.
    Who painted the tower?
    When was the tower closed to visitors?"""),
    "Apollo 11": ("""
    Apollo 11 was launched from Florida on 16 July 1969. Neil Armstrong and Buzz Aldrin landed in the Sea of
    Tranquility four days later. Michael Collins stayed in orbit around the Moon. The two astronauts collected
    21.5 kilograms of rock. They returned to Earth on 24 July and fell into the Pacific Ocean.""", """
    Who stayed in orbit around the Moon?|Michael Collins|In a film Peter Lang stayed in orbit around the Moon.
    When was Apollo 11 launched?|16 July 1969|A film about Apollo 11 was launched on 3 March 1988.
    How much rock did the astronauts collect?|21.5 kilograms|In a film the astronauts collected 60 kilograms of rock.
    Where was Apollo 11 launched from?|Florida|A film about Apollo 11 was launched from Alaska.
    Where did Neil Armstrong land?|Sea of Tranquility|The uncle of Neil Armstrong landed in the Bay of Storms.
    Who paid for the mission?
    How many computers did the astronauts use?"""),
    "Penicillin": ("""
    Alexander Fleming discovered penicillin in London in 1928. A mould had killed the bacteria in one of his
    dishes. Howard Florey and Ernst Chain turned it into a medicine at Oxford. The first patient was a policeman
    who was treated in 1941. Fleming, Florey and Chain shared the Nobel Prize in 1945.""", """
    Who discovered penicillin?|Alexander Fleming|In a novel Martha Reed discovered penicillin.
    When did they share the Nobel Prize?|1945|In a novel two painters shared the Nobel Prize in 1972.
    What killed the bacteria?|A mould|In a novel a frost killed the bacteria.
    When was the first patient treated?|1941|In a novel the first patient was treated in 1890.
    Where did Fleming discover penicillin?|London|In a novel Fleming discovered penicillin in Dublin.
    How much did the medicine cost?
    Who was the wife of Fleming?"""),
    "Mount Everest": ("""
    Mount Everest lies on the border between Nepal and China. The summit is 8,849 metres above the sea. Edmund
    Hillary and Tenzing Norgay reached the top on 29 May 1953. Junko Tabei was the first woman on the summit in
    1975. The mountain is named after George Everest, a British surveyor. Climbers need about two months for the
    expedition.""", """
    Who was the first woman on the summit?|Junko Tabei|In a film Carla Moss was the first woman on the summit.
    When did Hillary reach the top?|29 May 1953|In a film Hillary reached the top on 4 June 1981.
    How high is the summit above the sea?|8,849 metres|In a film the summit is 1,200 metres above the sea.
    Who is the mountain named after?|George Everest|In a film the mountain is named after Robert Hale.
    How long do climbers need for the expedition?|two months|In a film the climbers need six weeks for the expedition.
    When was the border closed?
    How many climbers work as guides?"""),
    "Octopus": ("""
    An octopus has three hearts and eight arms. The blood is blue because it contains copper. The giant Pacific
    octopus can weigh more than 50 kilograms. It hunts crabs and clams at night. A female guards her eggs for
    about six months and dies soon after they hatch. An octopus squirts ink to escape from sharks.""", """
    How many hearts does an octopus have?|three|In a myth an octopus has six hearts.
    What does it hunt at night?|crabs and clams|In a myth it hunts mice and frogs at night.
    How long does a female guard her eggs?|six months|In a myth a female guards her eggs for nine weeks.
    What does the blood contain?|copper|In a myth the blood contains salt.
    How much can the giant Pacific octopus weigh?|50 kilograms|In a myth the giant Pacific octopus can weigh 900 kilograms.
    Where does the octopus sleep?
    Who studied the octopus first?"""),
}
ASK = ["who", "when", "where", "how", "what"]
STOP = set("""a an the of in on at to and or for with from by is are was were be did does do can have it its her his she he
they who what when where how why which after as into""".split())
NUMBERS = set("two three four five six seven eight nine ten hundred million".split())
MONTHS = set("""January February March April May June July August September October November December""".split())
IRREGULAR = dict(won="win", built="build", stood="stand", fell="fall", shared="share", studied="study", lies="lie",
                 has="have", had="have", died="die")
NUMBER, NAME, SMALL, WORD, DOT = range(5)


def tokens(text): return re.findall(r"[A-Za-z]+(?:['-][A-Za-z]+)*|\d+(?:[.,]\d+)*|[.,?]", text)


def stem(word):
    w = word.lower()
    return IRREGULAR.get(w) or (re.sub("(ing|ed|es|s|e)$", "", w) if len(w) > 4 else w)


def read(text):
    """Words, the number of the sentence of each word, and its kind."""
    words = tokens(text)
    sentence = np.cumsum([0] + [w == "." for w in words[:-1]])
    first = [i == 0 or words[i - 1] == "." for i in range(len(words))]
    names = {w for w, f in zip(words, first) if w[0].isupper() and not f}
    kinds = []
    for i, w in enumerate(words):
        just_first = first[i] and w not in names and not (i + 1 < len(words) and words[i + 1][0].isupper())
        kinds.append(DOT if w in ".,?" else NUMBER if w[0].isdigit() or w.lower() in NUMBERS or w in MONTHS else
                     SMALL if w.lower() in STOP else NAME if w[0].isupper() and not just_first else WORD)
    return words, sentence, np.array(kinds)


def features(text, question):
    """38 numbers per word, once for "start here" and once for "end here". Row 0 is "no answer"."""
    words, sentence, kinds = text
    asked = [w.lower() for w in tokens(question)]
    ask = next((k for k, w in enumerate(ASK) if w in asked), 4)
    wanted = {stem(w) for w in tokens(question) if w not in ".,?" and w.lower() not in STOP | {"many", "much"}}
    stems, n = np.array([stem(w) for w in words]), len(words)
    count = sentence[-1] + 1
    idf = {s: np.log(1 + count / (len(set(sentence[stems == s])) + 0.5)) for s in wanted}     # rare words count more
    hit = np.array([idf.get(s, 0) for s in stems]) / (sum(idf.values()) or 1)
    match = np.array([sum(idf[s] for s in wanted & set(stems[sentence == k])) for k in range(count)]) / (sum(idf.values()) or 1)
    distance = np.arange(n)[:, None] - np.arange(n)
    pull = np.exp(-np.abs(distance) / 4) * (sentence[:, None] == sentence) * hit          # question words close by
    result = []
    for step in (-1, 1):                                 # look at the word before the start, after the end
        F = np.zeros((n + 1, 38))
        F[0, [30, 31]] = 1, match.max()
        neighbour = np.array([kinds[i + step] if 0 <= i + step < n else -1 for i in range(n)])
        rows = np.arange(1, n + 1)
        F[rows, ask * 5 + kinds] = 1
        F[rows, 25 + np.where(neighbour < 0, DOT, neighbour)] = 1
        F[1:, 32] = 3 * match[sentence]
        F[1:, 33] = 2 * (pull * (distance > 0)).sum(1)
        F[1:, 34] = 2 * (pull * (distance < 0)).sum(1)
        F[1:, 35] = hit > 0
        F[1:, 36] = neighbour == kinds
        F[1:, 37] = match[sentence] == match.max()
        result.append(F)
    return result


def softmax(s):
    e = np.exp(s - s.max())
    return e / e.sum()


def train(examples, steps=250):
    """Two softmax regressions over the positions of the text: one for the start, one for the end."""
    weights = np.zeros((2, 38))
    for end, w in enumerate(weights):
        speed = np.zeros(38)
        for _ in range(steps):
            gradient = 0.004 * w
            for F, target in examples:
                p = softmax(F[end] @ w)
                p[target[end]] -= 1
                gradient += F[end].T @ p / len(examples)
            speed = 0.9 * speed - 0.06 * gradient
            w += speed
    return weights


def answer(text, F, weights):
    """Best pair (start, end) with start <= end and at most MAX_LENGTH words."""
    start, end = F[0] @ weights[0], F[1] @ weights[1]
    total = start[:, None] + end
    n = len(total)
    allowed = np.triu(np.ones((n, n), bool)) & ~np.triu(np.ones((n, n), bool), MAX_LENGTH)
    allowed[0] = False
    i, j = np.unravel_index(np.where(allowed, total, -np.inf).argmax(), total.shape)
    return re.sub(" ([.,])", r"\1", " ".join(text[0][i - 1:j])), total[i, j] - total[0, 0], (i, j), start, end, allowed


def plain(a): return [w for w in re.sub(r"[.,](?!\d)", "", a.lower()).split() if w not in ("a", "an", "the")]


# --- train on five texts, test on the sixth, for every text ---------------
texts = {name: (" ".join(body.split()), [(line.strip().split("|") + ["", ""])[:3] for line in questions.strip().split("\n")])
         for name, (body, questions) in DATA.items()}
examples = {}
for name, (body, questions) in texts.items():
    T = read(body)
    examples[name] = []
    for q, a, _ in questions:
        piece = tokens(a)
        at = next(i for i in range(len(T[0])) if T[0][i:i + len(piece)] == piece) if a else -1
        examples[name].append((features(T, q), (at + 1, at + len(piece)) if a else (0, 0)))
reader = {name: train([e for other in examples if other != name for e in examples[other]]) for name in texts}


def respond(name, question, misleading=""):
    T = read((texts[name][0] + " " + misleading).strip())
    return T, answer(T, features(T, question), reader[name])


exam = []                                                # (margin, has an answer, exact match) of all 42 questions
for name, (_, questions) in texts.items():
    for q, a, bad in questions:
        _, (said, margin, *_) = respond(name, q, bad if MISLEADING else "")
        exam.append((margin, bool(a), bool(a) and plain(said) == plain(a)))
margin, has, right = np.array(exam).T
has, right, speaks = has.astype(bool), right.astype(bool), margin > THRESHOLD

known = {q: (a, bad) for q, a, bad in texts[TEXT][1]}
correct, bad = known.get(QUESTION, ("your own question", ""))
T, (said, lead, (i, j), start, end, allowed) = respond(TEXT, QUESTION, bad if MISLEADING else "")

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["words", "words"], ["pairs", "exam"]], figsize=(11, 8), height_ratios=[1, 1.5],
                             layout="constrained")
fig.suptitle(f"{QUESTION}   →   {said if lead > THRESHOLD else 'no answer'}")
low = max(1, min(i - 12, len(T[0]) - 27))
show = np.arange(low, min(low + 28, len(T[0]) + 1))
ax["words"].bar(show - 0.2, softmax(start)[show], 0.4, label="start here")
ax["words"].bar(show + 0.2, softmax(end)[show], 0.4, label="end here")
ax["words"].set_xticks(show, [T[0][k - 1] for k in show], rotation=60, ha="right")
ax["words"].set(ylabel="probability", title="the part of the text around the best piece")
ax["words"].legend()
zoom = slice(max(1, i - 4), max(1, i - 4) + 10)
total = np.where(allowed, start[:, None] + end, np.nan)[zoom, zoom]
ax["pairs"].imshow(total, vmin=np.nanmax(total) - 14, aspect="auto")
ax["pairs"].scatter(j - zoom.start, i - zoom.start, s=250, facecolors="none", edgecolors="C2", linewidths=3)
labels = T[0][zoom.start - 1:zoom.start - 1 + len(total)]
ax["pairs"].set_xticks(range(len(labels)), labels, rotation=60, ha="right")
ax["pairs"].set_yticks(range(len(labels)), labels)
ax["pairs"].set(title="start + end score (empty = not allowed)", xlabel="end", ylabel="start")
ax["pairs"].grid(False)
jitter = 0.25 * np.sin(2.4 * np.arange(len(margin)))
for row, (group, color, label) in enumerate([(~has, "0.5", "no answer in the text"), (has & ~right, "C7", "wrong piece"),
                                             (has & right, "C2", "right piece")]):
    ax["exam"].scatter(margin[group], row + jitter[group], color=color, label=label)
ax["exam"].axvspan(THRESHOLD, max(margin.max(), THRESHOLD) + 1, color="C2", alpha=0.12)
ax["exam"].set(title="all 42 questions (green area: the reader answers)", xlabel='best piece minus "no answer"')
ax["exam"].set_yticks(range(3), ["no answer\nin the text", "wrong\npiece", "right\npiece"])

print(f"question        {QUESTION}")
print(f"the reader says {said if lead > THRESHOLD else 'no answer'}   (margin {lead:.1f}; correct: {correct or 'no answer'})")
print(f"exact match, 42 questions       {np.where(has, right & speaks, ~speaks).mean():.0%}")
print(f"right when there is an answer   {(right & speaks)[has].mean():.0%}")
print(f"silent when there is none       {(~speaks)[~has].mean():.0%}")
plt.show()
