"""History of LLMs: model cards from the Transformer to today.

The same table of models as on the page: release date, size, data and weights. Draws the timeline
(size against date, open vs closed, mixture-of-experts lines) and the tokens-per-parameter plot.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SHOW = "all"        # "all", "moe" (mixture of experts only) or "open" (open weights only)
SELECTED = "GPT-3"  # the model whose card is printed
TOKENS_PER_PARAM = 20  # Chinchilla's rule of thumb, drawn as a dashed line

# name, maker, date, total params (B), active params (B, MoE), training tokens (T), context, weights, era
MODELS = [
    ("Transformer", "Google", 2017.45, 0.213, None, None, 512, "open", 0),
    ("GPT-1", "OpenAI", 2018.45, 0.117, None, None, 512, "open", 1),
    ("BERT", "Google", 2018.8, 0.34, None, None, 512, "open", 1),
    ("GPT-2", "OpenAI", 2019.12, 1.5, None, None, 1024, "open", 2),
    ("T5", "Google", 2019.8, 11, None, 1.0, 512, "open", 2),
    ("GPT-3", "OpenAI", 2020.4, 175, None, 0.3, 2048, "closed", 2),
    ("Switch Transformer", "Google", 2021.05, 1571, 0.8, None, 512, "open", 2),
    ("Codex", "OpenAI", 2021.55, 12, None, None, None, "closed", 2),
    ("Gopher", "DeepMind", 2021.95, 280, None, 0.3, 2048, "closed", 2),
    ("InstructGPT", "OpenAI", 2022.05, 175, None, None, 2048, "closed", 3),
    ("Chinchilla", "DeepMind", 2022.2, 70, None, 1.4, 2048, "closed", 2),
    ("PaLM", "Google", 2022.3, 540, None, 0.78, 2048, "closed", 2),
    ("BLOOM", "BigScience", 2022.55, 176, None, 0.37, 2048, "open", 4),
    ("ChatGPT", "OpenAI", 2022.91, None, None, None, 4096, "closed", 3),
    ("LLaMA", "Meta", 2023.15, 65, None, 1.4, 2048, "open", 4),
    ("GPT-4", "OpenAI", 2023.2, None, None, None, 32768, "closed", 3),
    ("Claude", "Anthropic", 2023.2, None, None, None, 100000, "closed", 3),
    ("Llama 2", "Meta", 2023.55, 70, None, 2.0, 4096, "open", 4),
    ("Mistral 7B", "Mistral", 2023.72, 7.3, None, None, 8192, "open", 4),
    ("Mixtral 8x7B", "Mistral", 2023.95, 46.7, 12.9, None, 32768, "open", 4),
    ("Gemini 1.0", "Google", 2023.95, None, None, None, 32768, "closed", 4),
    ("Gemini 1.5 Pro", "Google", 2024.12, None, None, None, 1000000, "closed", 4),
    ("Claude 3 Opus", "Anthropic", 2024.2, None, None, None, 200000, "closed", 4),
    ("Llama 3", "Meta", 2024.3, 70, None, 15, 8192, "open", 4),
    ("GPT-4o", "OpenAI", 2024.37, None, None, None, 128000, "closed", 4),
    ("Claude 3.5 Sonnet", "Anthropic", 2024.47, None, None, None, 200000, "closed", 4),
    ("o1", "OpenAI", 2024.7, None, None, None, 128000, "closed", 5),
    ("Qwen2.5", "Alibaba", 2024.72, 72, None, 18, 131072, "open", 4),
    ("DeepSeek-V3", "DeepSeek", 2024.98, 671, 37, 14.8, 131072, "open", 4),
    ("DeepSeek-R1", "DeepSeek", 2025.05, 671, 37, None, 131072, "open", 5),
    ("Claude 3.7 Sonnet", "Anthropic", 2025.15, None, None, None, 200000, "closed", 5),
    ("Gemini 2.5 Pro", "Google", 2025.22, None, None, None, 1000000, "closed", 5),
    ("Llama 4 Maverick", "Meta", 2025.27, 400, 17, None, 1000000, "open", 4),
    ("Qwen3", "Alibaba", 2025.32, 235, 22, 36, 131072, "open", 5),
    ("Claude Opus 4", "Anthropic", 2025.4, None, None, None, 200000, "closed", 5),
    ("Kimi K2", "Moonshot", 2025.53, 1000, 32, 15.5, 131072, "open", 5),
    ("gpt-oss-120b", "OpenAI", 2025.6, 117, 5.1, None, 131072, "open", 5),
    ("GPT-5", "OpenAI", 2025.6, None, None, None, 400000, "closed", 5),
]
ERAS = ["architecture", "pretrain, then adapt", "scale", "alignment", "open weights & efficiency", "reasoning"]


def shown(m):
    if SHOW == "moe":
        return m[4] is not None
    if SHOW == "open":
        return m[7] == "open"
    return True


models = [m for m in MODELS if shown(m)]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")

# timeline: size (log) against date; undisclosed sizes in a band at the top
TOP = 4000
for name, org, date, p, a, t, ctx, w, era in models:
    y = p if p is not None else TOP
    c = f"C{era}"
    if a is not None:                       # MoE: line from total down to active parameters
        ax.plot([date, date], [a, y], color=c, lw=1.8, alpha=0.7)
        ax.plot(date, a, ".", color=c)
    ax.plot(date, y, "o", ms=8 if name == SELECTED else 6, mfc=c if w == "open" else "white", mec=c, mew=1.8)
    if name in ("GPT-1", "BERT", "GPT-3", "PaLM", "LLaMA", "DeepSeek-V3", "Kimi K2", SELECTED):
        ax.annotate(name, (date, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
ax.axhspan(2000, 9000, color="0.6", alpha=0.15)
ax.text(2017.3, 5500, "size not disclosed", fontsize=8, color="0.4")
ax.set(yscale="log", ylim=(0.08, 9000), xlim=(2017.2, 2026), xlabel="release",
       ylabel="parameters (billions)", title="Filled = open weights, line = MoE total → active")
for k, e in enumerate(ERAS):
    ax.plot([], [], "o", color=f"C{k}", label=e)
ax.legend(fontsize=7, loc="lower right")

# tokens per parameter: where each model sits relative to Chinchilla's line
xs = np.logspace(np.log10(4), np.log10(2000), 50)
bx.plot(xs, TOKENS_PER_PARAM * xs / 1000, "--", color="0.5", label=f"{TOKENS_PER_PARAM} tokens per parameter")
ratios = {}
for name, org, date, p, a, t, ctx, w, era in models:
    if t is None or p is None:
        continue
    n = a if a is not None else p              # compute per token depends on the active parameters
    ratios[name] = t * 1000 / n
    bx.plot(n, t, "o", color=f"C{era}")
    bx.annotate(name, (n, t), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5)
bx.set(xscale="log", yscale="log", xlabel="parameters used per token (billions)",
       ylabel="training tokens (trillions)", title="Training data against model size")
bx.legend(fontsize=8)

card = next((m for m in MODELS if m[0] == SELECTED), None)
if card:
    name, org, date, p, a, t, ctx, w, era = card
    print(f"{name} ({org}, {date:.2f}): {p if p is not None else 'undisclosed'} B parameters"
          + (f", {a} B active" if a is not None else "")
          + (f", {t} T tokens" if t is not None else "") + f", context {ctx}, {w} weights, era: {ERAS[era]}")
print(f"models shown: {len(models)}, open weights: {sum(m[7] == 'open' for m in models)}, "
      f"size disclosed: {sum(m[3] is not None for m in models)}")
for name, r in sorted(ratios.items(), key=lambda kv: kv[1]):
    print(f"  {name:14s} {r:7.0f} tokens per parameter")
plt.show()
