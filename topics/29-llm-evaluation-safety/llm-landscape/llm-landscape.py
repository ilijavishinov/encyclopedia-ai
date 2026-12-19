"""Modern LLMs compared: scorecards and how they differ.

Redraws the page's December 2026 snapshot: one scorecard, total against active
parameters of open-weight models, and what it takes to store and run one of them.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BOARD = "aa"               # arena, expert, agent, aa, hle, fswe, swe
MODEL = "DeepSeek V4-Pro"  # any key of ARCHITECTURES
BITS = 8                   # weight precision: 16, 8 or 4
GPU_GB = 80                # memory of one GPU

# Scores come from aggregators and vendor tables (sources on the page): indicative, not authoritative.
BOARDS = {                 # key: (title, where the axis starts, [(model, score, lab)])
    "arena": ("LMArena text, multi-turn (Elo)", 1500, [
        ("GPT-6.3 Astra", 1564, "OpenAI"), ("Gemini 4 Argon", 1542, "Google"),
        ("Gemini 4 Carbon", 1540, "Google")]),
    "expert": ("LMArena expert prompts (Elo)", 1520, [
        ("Gemini 4 Carbon", 1558, "Google"), ("Claude Opus 5.5", 1554, "Anthropic")]),
    "agent": ("LMArena Agent Index", 1200, [
        ("Claude Fable 5.2", 1448.5, "Anthropic"), ("Claude Opus 5.5", 1342.1, "Anthropic")]),
    "aa": ("Artificial Analysis Intelligence Index", 40, [
        ("Claude Fable 5.2", 65, "Anthropic"), ("GPT-6.3 Astra", 64, "OpenAI"),
        ("GPT-6.2 Astra", 62, "OpenAI"), ("Gemini 4 Neon", 62, "Google"), ("Grok 4.6", 61, "xAI"),
        ("Gemini 4 Carbon", 60, "Google"), ("Gemini 3.7 Flash", 56, "Google")]),
    "hle": ("Humanity's Last Exam, with tools (%)", 0, [
        ("Claude Fable 5.2", 74.2, "Anthropic"), ("Claude Opus 5.5", 67.7, "Anthropic"),
        ("Claude Fable 5.1", 65.6, "Anthropic"), ("GPT-6 Astra", 57.2, "OpenAI")]),
    "fswe": ("FrontierSWE v2 (%)", 0, [
        ("Claude Fable 5.2", 69.9, "Anthropic"), ("GPT-6 Astra", 65.5, "OpenAI"),
        ("Gemini 4 Argon", 55.0, "Google")]),
    "swe": ("SWE-bench Verified, open-weight models (%)", 0, [
        ("DeepSeek V4-Pro", 80.6, "DeepSeek"), ("Qwen 3.7-Max", 80.4, "Alibaba"),
        ("Kimi K2.6", 80.2, "Moonshot")]),
}
LAB_COLORS = {"Anthropic": "C1", "OpenAI": "C2", "Google": "C0", "xAI": "C4", "DeepSeek": "C3",
              "Alibaba": "C5", "Moonshot": "C6"}
ARCHITECTURES = {          # model: (total parameters, active per token), both in billions
    "DeepSeek V4-Pro": (1600, 49), "DeepSeek V4-Flash": (284, 13), "Kimi K3": (2800, 104), "GLM-5": (744, 40),
    "Qwen3.5": (397, 17), "Mistral Large 4": (1000, 49), "Muse Spark Open (Meta)": (816, 42),
    "MiMo-V2.6 Pro": (1020, 42), "Gemma 26B A4B": (26, 3.8), "LFM2.5-24B-A2B": (24, 2.45),
    "dense 70B (reference)": (70, 70),
}
LABEL_OFFSETS = {          # (dx, dy, alignment) in points, so that close labels do not overlap
    "Mistral Large 4": (-7, 6, "right"), "DeepSeek V4-Pro": (7, 5, "left"), "MiMo-V2.6 Pro": (7, -9, "left"),
    "Muse Spark Open (Meta)": (-3, -13, "right"), "GLM-5": (-7, 0, "right"), "Kimi K3": (-8, -3, "right"),
}


def win_rate(rating_gap):
    """Chance that the higher-rated model is preferred (the Bradley-Terry / Elo formula)."""
    return 1 / (1 + 10 ** (-rating_gap / 400))


def flops_per_token(active_billion):
    """One multiplication and one addition per active parameter, in GFLOP."""
    return 2 * active_billion


def weight_memory_gb(total_billion, bits):
    """Every expert must be stored, also those not used for this token."""
    return total_billion * bits / 8


# --- compute ------------------------------------------------------------
title, axis_start, rows = BOARDS[BOARD]
rows = sorted(rows, key=lambda row: -row[1])
names, values, labs = zip(*rows)
total, active = ARCHITECTURES[MODEL]
memory = weight_memory_gb(total, BITS)
gpus = int(np.ceil(memory / GPU_GB))

# --- draw ---------------------------------------------------------------
fig, (top, ax) = plt.subplots(2, 1, figsize=(8, 8.5), height_ratios=[1, 1.5], layout="constrained")
bars = top.barh(names, np.array(values) - axis_start, 0.65, left=axis_start,
                color=[LAB_COLORS[lab] for lab in labs])
top.bar_label(bars, [f"{v:g}" for v in values], padding=4)
top.invert_yaxis()
top.grid(False, axis="y")
top.set(title=f"{title}   (axis starts at {axis_start})",
        xlim=(axis_start, max(values) + 0.4 * (max(values) - axis_start)))
for lab in dict.fromkeys(labs):
    top.bar(axis_start, 0, color=LAB_COLORS[lab], label=lab)      # empty bars, only for the legend
top.legend(loc="lower right")

ax.plot([1.5, 200], [1.5, 200], color="0.6", ls="--", label="dense: active = total")
for name, (n_total, n_active) in ARCHITECTURES.items():
    color = "C1" if name == MODEL else "0.5" if name.startswith("dense") else "C0"
    ax.plot(n_total, n_active, "o", color=color, ms=9 if name == MODEL else 6)
    dx, dy, align = LABEL_OFFSETS.get(name, (7, -3, "left"))
    ax.annotate(name, (n_total, n_active), xytext=(dx, dy), textcoords="offset points",
                ha=align, fontsize=8.5)
ax.set(xscale="log", yscale="log", xlim=(15, 5500), ylim=(1.5, 200),
       title="Open-weight models (reported sizes)", xlabel="total parameters (must be stored)",
       ylabel="active parameters per token (must be computed)")
ax.set_xticks([30, 100, 300, 1000, 3000], ["30B", "100B", "300B", "1T", "3T"])
ax.set_yticks([2, 5, 10, 20, 50, 100], ["2B", "5B", "10B", "20B", "50B", "100B"])
ax.legend(loc="upper left")

print(f"scorecard              {title}: {names[0]} leads with {values[0]:g}")
if "Elo" in title:
    lead = values[0] - values[1]
    print(f"lead over second       {lead:g} points = {win_rate(lead):.1%} of comparisons won")
print(f"model                  {MODEL} at {BITS} bits per weight")
print(f"FLOPs per token        {flops_per_token(active):.1f} GFLOP (2 x {active}B active parameters)")
print("weights in memory      " + (f"{memory / 1000:.2f} TB" if memory >= 1000 else f"{memory:.0f} GB"))
print(f"{GPU_GB} GB GPUs for weights  {gpus}")
print(f"active fraction        {active / total:.1%}")
plt.show()
