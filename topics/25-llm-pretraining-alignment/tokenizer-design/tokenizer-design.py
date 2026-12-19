"""Tokenizer design: vocabulary size and fairness between languages.

Trains byte-pair encoding on a small parallel text in six languages and counts
how many tokens the same sentences cost in each of them.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
VOCABULARY = 500         # vocabulary size (260 to 1900)
ENGLISH_SHARE = 0.9      # share of English in the tokenizer's training text
START = "bytes"          # starting alphabet: bytes or characters
SENTENCE = 0             # test sentence shown in the output (0 to 3)

# 24 simple sentences per language (only the words matter here), and 4 test sentences in new combinations
TRAIN = {
    "English": (
        "The children play in the garden. My sister reads a new book. We drink coffee every morning. The "
        "train leaves at eight in the morning. The water in the lake is cold today. My brother works in a "
        "small shop. The old house is near the river. I buy bread and milk in the city. The teacher writes "
        "a letter to the parents. The weather is beautiful today. The dog sleeps under the table. We learn "
        "a new language at school. The door of the shop is open. She sings a song for her friends. The sun "
        "is warm in the morning. My friend has a red bicycle. The children go to school by bus. The book is "
        "on the table. We eat fish and rice in the evening. The city is big and the streets are full. My "
        "mother works in the garden. The night is cold and quiet. He writes a book about the river. The "
        "small dog drinks water. "
    ),
    "Spanish": (
        "Los niños juegan en el jardín. Mi hermana lee un libro nuevo. Bebemos café cada mañana. El tren "
        "sale a las ocho de la mañana. El agua del lago está fría hoy. Mi hermano trabaja en una tienda "
        "pequeña. La casa vieja está cerca del río. Compro pan y leche en la ciudad. La maestra escribe una "
        "carta a los padres. Hoy hace buen tiempo. El perro duerme debajo de la mesa. Aprendemos un idioma "
        "nuevo en la escuela. La puerta de la tienda está abierta. Ella canta una canción para sus amigos. "
        "El sol calienta por la mañana. Mi amigo tiene una bicicleta roja. Los niños van a la escuela en "
        "autobús. El libro está sobre la mesa. Por la noche comemos pescado y arroz. La ciudad es grande y "
        "las calles están llenas. Mi madre trabaja en el jardín. La noche es fría y tranquila. Él escribe "
        "un libro sobre el río. El perro pequeño bebe agua. "
    ),
    "German": (
        "Die Kinder spielen im Garten. Meine Schwester liest ein neues Buch. Wir trinken jeden Morgen "
        "Kaffee. Der Zug fährt um acht Uhr morgens ab. Das Wasser im See ist heute kalt. Mein Bruder "
        "arbeitet in einem kleinen Laden. Das alte Haus ist in der Nähe des Flusses. Ich kaufe Brot und "
        "Milch in der Stadt. Die Lehrerin schreibt den Eltern einen Brief. Das Wetter ist heute schön. Der "
        "Hund schläft unter dem Tisch. Wir lernen in der Schule eine neue Sprache. Die Tür des Ladens ist "
        "offen. Sie singt ein Lied für ihre Freunde. Die Sonne ist am Morgen warm. Mein Freund hat ein "
        "rotes Fahrrad. Die Kinder fahren mit dem Bus zur Schule. Das Buch liegt auf dem Tisch. Am Abend "
        "essen wir Fisch und Reis. Die Stadt ist groß und die Straßen sind voll. Meine Mutter arbeitet im "
        "Garten. Die Nacht ist kalt und still. Er schreibt ein Buch über den Fluss. Der kleine Hund trinkt "
        "Wasser. "
    ),
    "Turkish": (
        "Çocuklar bahçede oynuyor. Kız kardeşim yeni bir kitap okuyor. Her sabah kahve içiyoruz. Tren sabah "
        "saat sekizde kalkıyor. Gölün suyu bugün soğuk. Erkek kardeşim küçük bir dükkânda çalışıyor. Eski "
        "ev nehrin yakınında. Şehirde ekmek ve süt alıyorum. Öğretmen anne babalara bir mektup yazıyor. "
        "Bugün hava çok güzel. Köpek masanın altında uyuyor. Okulda yeni bir dil öğreniyoruz. Dükkânın "
        "kapısı açık. Arkadaşları için bir şarkı söylüyor. Güneş sabahları sıcaktır. Arkadaşımın kırmızı "
        "bir bisikleti var. Çocuklar okula otobüsle gidiyor. Kitap masanın üzerinde. Akşam balık ve pilav "
        "yiyoruz. Şehir büyük ve sokaklar dolu. Annem bahçede çalışıyor. Gece soğuk ve sessiz. Nehir "
        "hakkında bir kitap yazıyor. Küçük köpek su içiyor. "
    ),
    "Greek": (
        "Τα παιδιά παίζουν στον κήπο. Η αδερφή μου διαβάζει ένα καινούργιο βιβλίο. Πίνουμε καφέ κάθε πρωί. "
        "Το τρένο φεύγει στις οκτώ το πρωί. Το νερό της λίμνης είναι κρύο σήμερα. Ο αδερφός μου δουλεύει σε "
        "ένα μικρό μαγαζί. Το παλιό σπίτι είναι κοντά στο ποτάμι. Αγοράζω ψωμί και γάλα στην πόλη. Η "
        "δασκάλα γράφει ένα γράμμα στους γονείς. Ο καιρός είναι ωραίος σήμερα. Ο σκύλος κοιμάται κάτω από "
        "το τραπέζι. Μαθαίνουμε μια καινούργια γλώσσα στο σχολείο. Η πόρτα του μαγαζιού είναι ανοιχτή. "
        "Τραγουδάει ένα τραγούδι για τους φίλους της. Ο ήλιος είναι ζεστός το πρωί. Ο φίλος μου έχει ένα "
        "κόκκινο ποδήλατο. Τα παιδιά πηγαίνουν στο σχολείο με το λεωφορείο. Το βιβλίο είναι πάνω στο "
        "τραπέζι. Το βράδυ τρώμε ψάρι και ρύζι. Η πόλη είναι μεγάλη και οι δρόμοι είναι γεμάτοι. Η μητέρα "
        "μου δουλεύει στον κήπο. Η νύχτα είναι κρύα και ήσυχη. Γράφει ένα βιβλίο για το ποτάμι. Ο μικρός "
        "σκύλος πίνει νερό. "
    ),
    "Hindi": (
        "बच्चे बगीचे में खेलते हैं। मेरी बहन एक नई किताब पढ़ती है। हम हर सुबह कॉफ़ी पीते हैं। रेलगाड़ी सुबह "
        "आठ बजे जाती है। आज झील का पानी ठंडा है। मेरा भाई एक छोटी दुकान में काम करता है। पुराना घर नदी के "
        "पास है। मैं शहर में रोटी और दूध खरीदता हूँ। अध्यापिका माता-पिता को एक पत्र लिखती है। आज मौसम बहुत "
        "अच्छा है। कुत्ता मेज़ के नीचे सोता है। हम स्कूल में एक नई भाषा सीखते हैं। दुकान का दरवाज़ा खुला "
        "है। वह अपने दोस्तों के लिए एक गाना गाती है। सुबह सूरज गरम होता है। मेरे दोस्त के पास एक लाल साइकिल "
        "है। बच्चे बस से स्कूल जाते हैं। किताब मेज़ पर है। हम शाम को मछली और चावल खाते हैं। शहर बड़ा है और "
        "सड़कें भरी हुई हैं। मेरी माँ बगीचे में काम करती है। रात ठंडी और शांत है। वह नदी के बारे में एक "
        "किताब लिखता है। छोटा कुत्ता पानी पीता है। "
    ),
}
TEST = {
    "English": [
        "My brother reads a letter in the garden.",
        "The children drink milk every morning.",
        "The teacher buys a red table.",
        "The old friends sing near the lake.",
    ],
    "Spanish": [
        "Mi hermano lee una carta en el jardín.",
        "Los niños beben leche cada mañana.",
        "La maestra compra una mesa roja.",
        "Los viejos amigos cantan cerca del lago.",
    ],
    "German": [
        "Mein Bruder liest im Garten einen Brief.",
        "Die Kinder trinken jeden Morgen Milch.",
        "Die Lehrerin kauft einen roten Tisch.",
        "Die alten Freunde singen in der Nähe des Sees.",
    ],
    "Turkish": [
        "Erkek kardeşim bahçede bir mektup okuyor.",
        "Çocuklar her sabah süt içiyor.",
        "Öğretmen kırmızı bir masa alıyor.",
        "Eski arkadaşlar gölün yakınında şarkı söylüyor.",
    ],
    "Greek": [
        "Ο αδερφός μου διαβάζει ένα γράμμα στον κήπο.",
        "Τα παιδιά πίνουν γάλα κάθε πρωί.",
        "Η δασκάλα αγοράζει ένα κόκκινο τραπέζι.",
        "Οι παλιοί φίλοι τραγουδούν κοντά στη λίμνη.",
    ],
    "Hindi": [
        "मेरा भाई बगीचे में एक पत्र पढ़ता है।",
        "बच्चे हर सुबह दूध पीते हैं।",
        "अध्यापिका एक लाल मेज़ खरीदती है।",
        "पुराने दोस्त झील के पास गाते हैं।",
    ],
}
LANGUAGES = list(TRAIN)

# --- turn words into numbers: bytes, or characters -------------------------
characters = list(dict.fromkeys("".join(f" {w}" for t in TRAIN.values() for w in t.split())))
pieces = [bytes([b]) for b in range(256)] if START == "bytes" else [c.encode() for c in characters]
start_size = len(pieces)


def spell(word):
    """A word with its leading space, in the smallest units."""
    text = " " + word
    return list(text.encode()) if START == "bytes" else [characters.index(c) for c in text]


def merge(word, pair, new):
    out, i = [], 0
    while i < len(word):
        if tuple(word[i:i + 2]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return out


# --- byte-pair encoding on weighted word counts -----------------------------
weights = [round(1000 * ENGLISH_SHARE)] + [round(200 * (1 - ENGLISH_SHARE))] * 5
count, users = {}, {}                              # how often each word occurs, and in which languages
for language, w in zip(LANGUAGES, weights):
    for word in TRAIN[language].split():
        count[word] = count.get(word, 0) + w
        users.setdefault(word, set()).add(language)
spelled = {word: spell(word) for word in count}
tests = {(l, i): [spell(w) for w in t.split()] for l in LANGUAGES for i, t in enumerate(TEST[l])}

pair_count = {}
for word, s in spelled.items():
    for pair in zip(s, s[1:]):
        pair_count[pair] = pair_count.get(pair, 0) + count[word]


def tokens_per_language():
    return [sum(len(w) for i in range(4) for w in tests[l, i]) / 4 for l in LANGUAGES]


history, owner, shown = [tokens_per_language()], [], None
while start_size + len(owner) < 1900:
    pair = max(pair_count, key=lambda p: (pair_count[p], -p[0], -p[1]))
    if pair_count[pair] <= 0:
        break
    new = len(pieces)
    pieces.append(pieces[pair[0]] + pieces[pair[1]])
    used_by = set()
    for word, s in spelled.items():
        if pair[0] in s and pair[1] in s and pair in zip(s, s[1:]):
            merged = merge(s, pair, new)
            for p in zip(s, s[1:]):
                pair_count[p] -= count[word]
            for p in zip(merged, merged[1:]):
                pair_count[p] = pair_count.get(p, 0) + count[word]
            spelled[word] = merged
            used_by |= users[word]
    owner.append(used_by.pop() if len(used_by) == 1 else "several")
    tests = {key: [merge(w, pair, new) for w in words] for key, words in tests.items()}
    history.append(tokens_per_language())
    if len(pieces) == VOCABULARY:
        shown = {l: [t for w in tests[l, SENTENCE] for t in w] for l in LANGUAGES}
history = np.array(history)
sizes = start_size + np.arange(len(history))
at = min(VOCABULARY - start_size, len(history) - 1)

# --- draw ---------------------------------------------------------------
colors = dict(zip(LANGUAGES, ["C0", "C1", "C3", "C4", "C6", "C7"]), several="0.7")
fig, (top, low) = plt.subplots(2, 1, figsize=(8.5, 7), sharex=True, layout="constrained")
for k, l in enumerate(LANGUAGES):
    top.plot(sizes, history[:, k] / history[:, 0], color=colors[l], label=l)
top.set(title="tokens for the same sentences, compared with English", ylabel="token tax (English = 1)")
groups = ["English", "several"] + LANGUAGES[1:]
share = np.cumsum([[o == g for o in owner] for g in groups], axis=1)
low.stackplot(sizes[1:], share, colors=[colors[g] for g in groups], alpha=.75,
              labels=["only English"] + ["several languages"] + [f"only {g}" for g in groups[2:]])
low.set(title="who uses the learned entries?", xlabel="vocabulary size", ylabel="learned entries")
for ax in (top, low):
    ax.axvline(VOCABULARY, color="k", ls=":")
top.legend(ncols=2)
low.legend(loc="upper left")


def readable(token):
    try:
        return pieces[token].decode()
    except UnicodeDecodeError:
        return pieces[token].hex().upper()


print(f"vocabulary {start_size + at} = {start_size} {START} + {at} learned entries")
for k, l in enumerate(LANGUAGES):
    print(f"{l:<8} {history[at, k]:5.1f} tokens per sentence   tax {history[at, k] / history[at, 0]:.2f}")
if shown:
    for l in ("English", "Spanish"):
        print(f"{l}: {'|'.join(readable(t) for t in shown[l])}  ({len(shown[l])})")
if at:
    print(f"learned entries that only English uses: {owner[:at].count('English') / at:.0%}")
plt.show()
