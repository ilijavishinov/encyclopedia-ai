"""Document parsing & multimodal RAG: what survives parsing decides what can be retrieved.

A toy model: every question needs three key words on one page. Each parsing route (PDF text layer,
OCR + layout model, page screenshot) keeps each word with some probability; the right page must then
beat D distractor pages to land in the top 5.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom, norm

# --- knobs (same as on the page) ---------------------------------------
OCR_ERROR = 0.02        # character error rate of the OCR, 0 to 0.15
SHOT_HEIGHT = 448       # screenshot height in pixels: 224, 336, 448, 672, 896, 1344
PAGES = 300             # pages in the collection: 30, 100, 300, 1000, 3000, 10000
SEED = 3

N_Q, SIGMA, TOP, P_ACCIDENT = 300, 0.5, 5, 0.08
TYPES = ["body text", "table", "chart", "scanned page"]
ROUTES = {"text": "PDF text layer", "ocr": "OCR + layout model", "shot": "page screenshot (ColPali-style)"}
# three key words per question type: letter height as share of the page, OCR error multiplier, kind
WORDS = [[(1 / 75, 1, ""), (1 / 75, 1, ""), (1 / 75, 1, "")],
         [(1 / 95, 1, ""), (1 / 95, 1, ""), (1 / 95, 1, "header")],
         [(1 / 75, 1, ""), (1 / 90, 2, "image"), (0, 0, "graphic")],
         [(1 / 75, 3, "scan"), (1 / 75, 3, "scan"), (1 / 75, 3, "scan")]]

rng = np.random.default_rng(SEED)
length = rng.integers(4, 13, (4, N_Q, 3))     # letters per key word
u = rng.random((4, N_Q, 3))                   # common random numbers: a word survives if u < P(keep)
z = rng.normal(size=(4, N_Q))                 # score noise of the right page
row = rng.integers(0, 30, (4, N_Q))           # table row the question is about


def p_keep(route, t, w, ocr_error, height):
    """Probability that key word w of every question of type t survives this parsing route."""
    f, e, kind = WORDS[t][w]
    if route == "text":                       # no text for images or scans; flattened tables lose deep headers
        if kind in ("scan", "image", "graphic"):
            return np.zeros(N_Q)
        return (row[t] < 8).astype(float) if kind == "header" else np.ones(N_Q)
    if route == "ocr":                        # every letter must be read right; bar heights cannot be read
        return np.zeros(N_Q) if kind == "graphic" else (1 - min(0.95, ocr_error * e)) ** length[t, :, w]
    if kind == "graphic":
        return np.full(N_Q, 0.9)
    letters = height * f * (0.8 if kind == "scan" else 1)   # letter height in pixels
    return 1 / (1 + np.exp(-(letters - 4.5) / 0.8)) * np.ones(N_Q)


def top5(route, ocr_error=OCR_ERROR, height=SHOT_HEIGHT, pages=PAGES):
    """Share of questions of each type whose page lands in the top 5."""
    out = []
    for t in range(4):
        kept = sum(u[t, :, w] < p_keep(route, t, w, ocr_error, height) for w in range(3))
        score = kept + SIGMA * z[t]
        # chance that one distractor page beats it: it contains b of the key words by accident
        beat = sum(binom.pmf(b, 3, P_ACCIDENT) * norm.sf(score, b, SIGMA) for b in range(4))
        out.append(binom.cdf(TOP - 1, pages, beat).mean())
    return np.array(out)


# --- compute ------------------------------------------------------------
res = {r: top5(r) for r in ROUTES}
errors = np.linspace(0, 0.15, 31)
heights = [224, 336, 448, 672, 896, 1344]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained", width_ratios=[1.5, 1, 1])
x = np.arange(5)
for j, (r, name) in enumerate(ROUTES.items()):
    vals = np.append(res[r], res[r].mean())
    bars = ax[0].bar(x + 0.27 * (j - 1), vals, 0.25, color=f"C{[0, 1, 6][j]}", label=name)
    ax[0].bar_label(bars, fmt=lambda v: f"{v:.0%}", fontsize=7)
ax[0].set(xticks=x, xticklabels=TYPES + ["all (equal mix)"], ylabel="right page in top 5", ylim=(0, 1.12),
          title=f"{PAGES} pages, OCR error {OCR_ERROR:.1%}, screenshot {SHOT_HEIGHT} px")
ax[0].legend(fontsize=8, loc="upper right")

for j, r in enumerate(ROUTES):
    ax[1].plot(errors, [top5(r, ocr_error=e).mean() for e in errors], color=f"C{[0, 1, 6][j]}",
               ls="-" if r == "ocr" else "--", label=ROUTES[r])
    ax[2].plot(heights, [top5(r, height=h).mean() for h in heights], "o-", color=f"C{[0, 1, 6][j]}",
               ls="-" if r == "shot" else "--")
ax[1].axvline(OCR_ERROR, color="0.6", ls=":")
ax[1].set(xlabel="OCR character error rate", ylabel="all questions in top 5", ylim=(0, 1.05))
ax[1].legend(fontsize=8)
ax[2].axvline(SHOT_HEIGHT, color="0.6", ls=":")
ax[2].set(xlabel="screenshot height (pixels)", ylabel="all questions in top 5", ylim=(0, 1.05))

print("right page in the top 5:      " + "".join(f"{t:>14}" for t in TYPES + ["all"]))
for r, name in ROUTES.items():
    print(f"{name:<30}" + "".join(f"{v:>14.0%}" for v in np.append(res[r], res[r].mean())))
print(f"body-text letters in the screenshot: {SHOT_HEIGHT / 75:.1f} px")
plt.show()
