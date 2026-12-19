"""Context engineering: what should stay in the context of a long-running agent?

Simulates one agent run step by step. At every step the model reads its whole context again. Four strategies:
keep everything, clear old tool results, summarise at a limit, or store results in files.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
STRATEGY = "clear"    # upper plot: "keep", "clear", "compact", "files"
STEPS = 100
WINDOW = 2**17        # context window in tokens (128k)
CLEAN_AT = 0.5        # clean up when the window is this full
HALF_LENGTH = 200e3   # context length at which half of the details are missed
CACHING = True        # an unchanged beginning costs a tenth
SEED = 2

# assumptions of the toy
INSTRUCTIONS, WRITTEN, STUB, SUMMARY, RESULT, KEEP_NEWEST = 9000, 300, 30, 1500, 1800, 5     # tokens
CACHED_PRICE, OUTPUT_PRICE = 0.1, 5                                         # relative to a new input token
AFTER_CLEARING, AFTER_SUMMARY, FROM_FILE = 0.6, 0.5, 0.9                    # chance that a detail survives
NAMES = {"keep": ("keep everything", "C1"), "clear": ("clear old tool results", "C0"),
         "compact": ("summarise at the limit", "C6"), "files": ("results go to files", "C2")}
KINDS = {"instructions": "C6", "summary": "C3", "own text": "C2", "tool results": "C0"}


def simulate(strategy, sizes, reread):
    """One run. The context is a list of pieces [kind, tokens, step]. Returns one row per step."""
    context = [["instructions", INSTRUCTIONS, -1]]
    survives = np.ones(STEPS)                    # chance that the detail of a step can still be used
    cached, cost, read, rows, cleanups = 0, 0.0, 0.0, [], 0

    def length(pieces=None):
        return sum(p[1] for p in (context if pieces is None else pieces))

    def price(tokens):
        hit = min(cached, tokens) if CACHING else 0
        return CACHED_PRICE * hit + (tokens - hit)

    for t in range(STEPS):
        full = length() > CLEAN_AT * WINDOW
        if strategy == "clear" and full:         # all but the newest results become a stub
            old = [i for i, p in enumerate(context) if p[0] == "tool results"][:-KEEP_NEWEST]
            if old:
                cached = min(cached, length(context[:old[0]]))     # everything behind the change is new
                for i in old:
                    survives[context[i][2]] = AFTER_CLEARING
                    context[i] = ["own text", STUB, -1]
                cleanups += 1
        if strategy == "compact" and full and len(context) > 12:   # one extra call writes a summary
            cost += price(length()) + OUTPUT_PRICE * SUMMARY
            read += length()
            survives[:t - 3] *= AFTER_SUMMARY                      # the last three steps stay word for word
            context = [context[0], ["summary", SUMMARY, -1]] + context[-6:]
            cached = INSTRUCTIONS
            cleanups += 1
        now = length()
        if now + WRITTEN > WINDOW:
            break                                # the window is full, the run is over
        recent = np.arange(max(0, t - 80), t)
        weight = 0.5 ** ((t - recent) / 10)      # details are needed from recent steps more often
        available = np.average(survives[recent], weights=weight) if t else 1.0
        cost += price(now) + OUTPUT_PRICE * WRITTEN
        read += now
        rows.append([now, cost, available * 0.5 ** (now / HALF_LENGTH)]
                    + [sum(p[1] for p in context if p[0] == k) for k in KINDS])
        cached = now
        context.append(["own text", WRITTEN, -1])
        if strategy == "files":  # an extract and the file name; sometimes a piece is read again
            context.append(["tool results", 40 + 0.12 * sizes[t], t])
            survives[t] = FROM_FILE
            if reread[t] and t > 3:
                context.append(["tool results", 0.5 * RESULT, t])
        else:
            context.append(["tool results", sizes[t], t])
    return np.array(rows), read, cleanups


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
sizes = RESULT * np.clip(rng.gamma(1.5, 1 / 1.5, STEPS), 0.05, 4)
reread = rng.random(STEPS) < 0.25
runs = {s: simulate(s, sizes, reread) for s in NAMES}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["context", "context"], ["cost", "used"]], figsize=(9, 7), layout="constrained",
                             height_ratios=[1.3, 1])
rows = runs[STRATEGY][0]
step = np.arange(1, len(rows) + 1)
ax["context"].stackplot(step, rows[:, 3:].T / 1000, labels=list(KINDS), colors=list(KINDS.values()),
                        alpha=0.8)
ax["context"].axhline(WINDOW / 1000, color="C7", label="context window")
if STRATEGY in ("clear", "compact"):
    ax["context"].axhline(CLEAN_AT * WINDOW / 1000, color="k", ls="--", lw=1, label="clean-up point")
ax["context"].set(title=NAMES[STRATEGY][0], xlabel="step", ylabel="thousand tokens in the context",
                  xlim=(1, STEPS))
ax["context"].set_ylim(0, min(1.35 * WINDOW, 2.5 * rows[:, 0].max()) / 1000)
ax["context"].legend(ncols=3, loc="upper left", fontsize=8)
for s, (name, color) in NAMES.items():
    rows = runs[s][0]
    for key, y in [("cost", rows[:, 1] / 1e6), ("used", rows[:, 2])]:
        ax[key].plot(np.arange(1, len(rows) + 1), y, color=color, lw=3 if s == STRATEGY else 1.6, label=name)
        if len(rows) < STEPS:
            ax[key].plot(len(rows), y[-1], "x", color="C7", ms=10, mew=3)
ax["cost"].set(title="cost so far (million new-token prices)", xlabel="step", ylim=(0, None))
ax["cost"].legend(fontsize=8)
ax["used"].set(title="chance that a needed detail is used", xlabel="step", ylim=(0, 1.02))

print(f"{'':<26}steps   read   cost  used  clean-ups")
for s, (name, _) in NAMES.items():
    rows, read, cleanups = runs[s]
    print(f"{name:<26}{len(rows):>5}{read / 1e6:>6.1f}M{rows[-1, 1] / 1e6:>6.2f}M{rows[:, 2].mean():>6.0%}"
          f"{cleanups:>11}")
plt.show()
