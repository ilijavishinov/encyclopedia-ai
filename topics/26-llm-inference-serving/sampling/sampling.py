"""Decoding and sampling: from probabilities to the next token.

Applies temperature, top-k, top-p and min-p to the scores of a language model,
draws tokens, and shows how the cuts adapt to a confident and an unsure model.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CONTEXT = "The capital of France is"   # any key of CONTEXTS
TEMPERATURE = 1.0
TOP_K = 16             # keep the k most likely tokens (16 = off)
TOP_P = 1.0            # keep the smallest set with this total probability (1 = off)
MIN_P = 0.0            # keep tokens with at least this fraction of the top probability (0 = off)
SAMPLES = 200
SEED = 1

# illustrative hand-made logits, not from a real model
CONTEXTS = {
    "The capital of France is": (
        "Paris the a located Lyon France not one known beautiful in called Marseille home also rich",
        [6.8, 5.2, 4.6, 4.1, 3, 2.8, 2.6, 2.5, 2.3, 2.2, 2, 1.9, 1.6, 1.5, 1.4, 1]),
    "My favourite colour is": (
        "blue green red purple black yellow orange pink white teal grey definitely probably the a not",
        [4.2, 3.9, 3.7, 3.5, 3.2, 3.1, 3, 2.9, 2.8, 2.3, 2.2, 2.6, 2.1, 1.8, 1.5, 1.3]),
    "Once upon a time, there was a": (
        "little young princess king girl boy small man dragon beautiful very farmer wise cat poor great",
        [5, 4.6, 4.3, 4.2, 4.1, 3.9, 3.7, 3.6, 3.5, 3.4, 3.2, 3.1, 3, 2.9, 2.8, 2.7]),
}


def softmax(logits, temperature=1.0):
    z = np.array(logits) / temperature
    e = np.exp(z - z.max())
    return e / e.sum()


def next_token_distribution(logits, temperature=1.0, top_k=16, top_p=1.0, min_p=0.0):
    """Returns p after temperature, which tokens are kept, and the final distribution q."""
    p = softmax(logits, temperature)
    order = np.argsort(-p, kind="stable")                # most likely first
    keep = np.zeros(len(p), bool)
    keep[order[:top_k]] = True
    if top_p < 1:
        share = np.where(keep, p, 0) / p[keep].sum()     # what top-k left, renormalized
        before = np.cumsum(share[order]) - share[order]  # probability of all more likely tokens
        keep[order[before >= top_p - 1e-12]] = False     # already enough without this token
    keep &= p >= min_p * p.max()
    q = np.where(keep, p, 0)
    return p, keep, q / q.sum()


def entropy_bits(p):
    p = p[p > 0]
    return abs(-(p * np.log2(p)).sum())


# --- compute ------------------------------------------------------------
tokens, logits = CONTEXTS[CONTEXT]
tokens = tokens.split()
model = softmax(logits)
p, keep, q = next_token_distribution(logits, TEMPERATURE, TOP_K, TOP_P, MIN_P)
rng = np.random.default_rng(SEED)
draws = rng.choice(len(q), SAMPLES, p=q)
frequency = np.bincount(draws, minlength=len(q)) / SAMPLES

thresholds = np.linspace(0.05, 0.99, 95)
kept = {name: [next_token_distribution(z, top_p=t)[1].sum() for t in thresholds] for name,
        (_, z) in CONTEXTS.items()}

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 8), height_ratios=[1.5, 1], layout="constrained")
i = np.arange(len(tokens))
top.bar(i - 0.27, model, 0.25, color="0.6", label="model (T = 1)")
top.bar(i, np.where(keep, p, 0), 0.25, color="C0", label=f"after temperature T = {TEMPERATURE}")
if not keep.all():
    top.bar(i, np.where(keep, 0, p), 0.25, color="0.85", label="cut off")
top.bar(i + 0.27, q, 0.25, color="C6", label="final distribution q")
top.hlines(frequency, i + 0.1, i + 0.44, color="k", lw=2.5, label=f"frequency in {SAMPLES} samples")
top.set(title=f"“{CONTEXT} …”", ylabel="probability", xlim=(-0.6, len(i) - 0.4))
top.set_xticks(i, tokens, rotation=40, ha="right")
for label, kept_token in zip(top.get_xticklabels(), keep):
    label.set_color("k" if kept_token else "0.65")
top.legend(loc="upper right")

for name, counts in kept.items():
    bottom.step(thresholds, counts, where="post", label=f"“{name} …”", lw=2.5 if name == CONTEXT else 1.5)
bottom.axvline(TOP_P if TOP_P < 1 else 0.9, color="k", lw=1, ls="--")
dashed = f"your p = {TOP_P}" if TOP_P < 1 else "p = 0.9"
bottom.set(title=f"top-p adapts: tokens kept at T = 1 (dashed: {dashed})",
           xlabel="top-p", ylabel="tokens kept", xlim=(0.05, 1), ylim=(0, 16.5))
bottom.legend(loc="upper left")

print(f"tokens kept            {keep.sum()} / {len(tokens)}")
print(f"entropy of q           {entropy_bits(q):.2f} bits (model at T = 1: {entropy_bits(model):.2f})")
print(f"P(top token)           {q.max():.1%}")
print(f"{SAMPLES} samples            largest gap to q {abs(frequency - q).max():.1%}")
print("five samples          ", ", ".join(tokens[k] for k in draws[:5]))
for name, (_, z) in CONTEXTS.items():
    print(f"top-p = 0.9 keeps      {next_token_distribution(z, top_p=0.9)[1].sum():>2} tokens for “{name} …”")
plt.show()
