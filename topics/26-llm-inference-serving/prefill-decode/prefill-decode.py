"""Prefill vs decode.

Estimates how long one pass through an LLM takes, then simulates what happens to
running users when somebody sends a long prompt: in one pass, or cut into chunks.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MODEL = "8B"          # 8B (one GPU) or 70B (four GPUs)
USERS = 16            # users already receiving tokens
PROMPT = 8000         # tokens of the new prompt
BUDGET = 512          # tokens per pass when the prompt is cut into chunks, more than USERS

MODELS = {            # weights, GPUs, bytes of KV cache per token
    "8B": (8e9, 1, 131072),
    "70B": (70e9, 4, 327680),
}
N_WEIGHTS, GPUS, KV_BYTES = MODELS[MODEL]
BANDWIDTH = 3.35e12 * GPUS            # bytes per second (H100 data sheet)
FLOPS = 0.5 * 989e12 * GPUS           # we assume that half of the peak is reached
CONTEXT = 1000                        # tokens already in every running user's cache
ARRIVAL = 30.0                        # the new prompt arrives after 30 ms


def pass_time(tokens, cached=0):
    """Milliseconds for one pass, and the share of that time the calculators are busy."""
    fetch = (2 * N_WEIGHTS + cached * KV_BYTES) / BANDWIDTH * 1e3     # 2 bytes per weight
    calculate = 2 * N_WEIGHTS * tokens / FLOPS * 1e3                  # one multiply and one add per weight
    return np.maximum(fetch, calculate), calculate / np.maximum(fetch, calculate)


def simulate(chunked):
    """Returns a list of passes (start, end, prompt tokens, users who get a token) and the TTFT."""
    t, left, passes, ttft, extra = 0.0, PROMPT, [], None, 0
    while extra < 8:
        prompt = 0
        if t >= ARRIVAL and left:
            prompt = min(left, BUDGET - USERS) if chunked else left
        users = 0 if prompt and not chunked else USERS + (left == 0)
        cached = users * CONTEXT + (PROMPT - left if prompt else 0)
        end = t + pass_time(prompt + users, cached)[0]
        passes.append((t, end, prompt, users))
        t = end
        if prompt:
            left -= prompt
            if left == 0:
                ttft = t - ARRIVAL
        elif left == 0:
            extra += 1
    return passes, ttft


def longest_pause(passes):
    token_times = np.array([0.0] + [end for _, end, _, users in passes if users])
    return np.diff(token_times).max()


# --- compute ------------------------------------------------------------
bend = 2 * N_WEIGHTS / BANDWIDTH * FLOPS / (2 * N_WEIGHTS)
decode_ms, decode_busy = pass_time(USERS, USERS * CONTEXT)
prefill_ms, prefill_busy = pass_time(PROMPT)
runs = {"whole prompt in one pass": simulate(False), f"chunks, {BUDGET} tokens per pass": simulate(True)}

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(9, 8), height_ratios=[1.5, 1, 1], layout="constrained")
n = np.geomspace(1, 40000, 400)
axes[0].loglog(n, pass_time(n)[0], "k", lw=2)
axes[0].axvspan(1, bend, color="C0", alpha=0.08)
axes[0].axvspan(bend, 40000, color="C1", alpha=0.08)
axes[0].plot(USERS, decode_ms, "C0o", ms=9, label=f"decode pass ({USERS} tokens)")
axes[0].plot(PROMPT, prefill_ms, "C1o", ms=9, label=f"whole prompt ({PROMPT:,} tokens)")
axes[0].plot(BUDGET, pass_time(BUDGET, USERS * CONTEXT)[0], "C2o", ms=9,
             label=f"mixed pass ({BUDGET} tokens)")
axes[0].set(title=f"waiting for memory (blue) | busy calculating (orange), bend at {bend:.0f} tokens",
            xlabel="tokens processed in one pass", ylabel="time of the pass (ms)", xlim=(1, 40000))
axes[0].legend(loc="upper left")

longest = max(passes[-1][1] for passes, _ in runs.values())
for ax, (name, (passes, ttft)) in zip(axes[1:], runs.items()):
    for start, end, prompt, users in passes:
        color = "C0" if not prompt else "C2" if users else "C1"
        ax.barh(0, end - start, left=start, height=0.7, color=color, edgecolor="white", lw=0.5)
        if users:
            ax.plot(end, 1, "C0.", ms=5)
        if end >= ARRIVAL + ttft:
            ax.plot(end, 2, "C1.", ms=5)
    ax.plot([ARRIVAL, ARRIVAL + ttft], [2, 2], "k:", lw=1)
    ax.plot(ARRIVAL + ttft, 2, "C1o", ms=8)
    ax.set_yticks([0, 1, 2], ["GPU", "running users", "new user"])
    ax.set(title=f"{name}: first token after {ttft:.0f} ms, longest pause {longest_pause(passes):.1f} ms",
           xlabel="time (ms)", xlim=(0, longest), ylim=(2.5, -0.5))
    ax.grid(False)

print(f"bend of the curve       {bend:.0f} tokens per pass")
print(f"calculators busy        prefill {prefill_busy:.0%}, decode {decode_busy:.0%}")
print(f"normal time per token   {decode_ms:.1f} ms")
for name, (passes, ttft) in runs.items():
    print(f"{name:<30} first token {ttft:.0f} ms, longest pause {longest_pause(passes):.1f} ms")
plt.show()
