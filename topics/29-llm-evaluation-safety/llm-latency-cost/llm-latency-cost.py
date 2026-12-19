"""LLM latency, throughput and cost: what batching buys.

A roofline model of one LLM server: how the batch size trades the speed each user
sees against total throughput and the price per token, and where memory runs out.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MODEL = "8B on 1 GPU"     # any key of MODELS
BATCH = 32                # concurrent requests (1 to 256)
PROMPT_TOKENS = 2000
OUTPUT_TOKENS = 500
SLO = 20                  # each user must get at least this many tokens per second

MODELS = {                # name: (parameters, KV-cache bytes per token of context, GPUs)
    "8B on 1 GPU": (8e9, 131072, 1),
    "70B on 4 GPUs": (70e9, 327680, 4),
}
GPU_MEMORY = 80e9         # bytes
GPU_BANDWIDTH = 3.35e12   # bytes/s
GPU_FLOPS = 989e12 * 0.5  # about half of the peak is achieved in practice
GPU_PRICE = 2.5           # USD per hour
OVERHEAD = 0.002          # seconds per step for scheduling and communication


def serve(b):
    """Timing and cost with b requests in the batch (b can be an array)."""
    params, kv_bytes, gpus = MODELS[MODEL]
    weights = 2 * params                                  # 2 bytes per parameter (fp16)
    bandwidth, flops = GPU_BANDWIDTH * gpus, GPU_FLOPS * gpus
    context = PROMPT_TOKENS + OUTPUT_TOKENS / 2           # average length while decoding

    # one decode step: limited by reading weights + KV caches, or by arithmetic
    read = (weights + b * context * kv_bytes) / bandwidth
    compute = 2 * params * b / flops
    step = np.maximum(read, compute) + OVERHEAD
    prefill = max(2 * params * PROMPT_TOKENS / flops, weights / bandwidth) + OVERHEAD

    # in steady state every request's prefill also delays all b decoding users
    tpot = step + b * prefill / OUTPUT_TOKENS
    ttft = prefill + step
    throughput = b / tpot
    return {
        "TTFT": ttft, "TPOT": tpot, "speed": 1 / tpot, "throughput": throughput,
        "latency": ttft + (OUTPUT_TOKENS - 1) * tpot,
        "cost": GPU_PRICE * gpus / 3600 / throughput * 1e6,    # USD per million output tokens
    }


def largest_batch():
    """How many full KV caches fit next to the weights (10% of the memory is kept free)."""
    params, kv_bytes, gpus = MODELS[MODEL]
    free = 0.9 * (GPU_MEMORY * gpus - 2 * params)
    return int(free // ((PROMPT_TOKENS + OUTPUT_TOKENS) * kv_bytes))


# --- compute ------------------------------------------------------------
b = np.arange(1, 257)
curve = serve(b)
now, alone = serve(BATCH), serve(1)
b_max = largest_batch()
allowed = (b <= b_max) & (curve["speed"] >= SLO)
best = b[allowed][np.argmax(curve["throughput"][allowed])] if allowed.any() else None

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 7.5), height_ratios=[2.3, 1], layout="constrained")
fits = b <= max(b_max, 1)
top.axvspan(SLO, 1.08 * curve["speed"][0], color="C2", alpha=0.08)
top.axvline(SLO, color="C2", ls="--", lw=1.5, label=f"SLO: at least {SLO} tokens/s per user")
top.plot(curve["speed"][fits], curve["throughput"][fits], "C0", lw=2.5, label="batch size b = 1 to 256")
if b_max < 256:
    full = b >= max(b_max, 1)
    top.plot(curve["speed"][full], curve["throughput"][full], "0.6", ls="--", label=f"KV cache full (b > {b_max})")
for mark in (1, 8, 32, 128):
    point = curve["speed"][mark - 1], curve["throughput"][mark - 1]
    top.plot(*point, "C0o", ms=4)
    top.annotate(f"b = {mark}", point, xytext=(7, 5), textcoords="offset points", fontsize=9)
if best:
    top.plot(curve["speed"][best - 1], curve["throughput"][best - 1], "o", ms=12, mfc="none", mec="C2", mew=2.2,
             label=f"best batch that meets the SLO: b = {best}")
top.plot(now["speed"], now["throughput"], "o", ms=8, color="C1" if BATCH <= b_max else "C7", label=f"your b = {BATCH}")
top.set(title=MODEL, xlabel="speed per user (tokens/s)", ylabel="total throughput (tokens/s)",
        xlim=(0, 1.08 * curve["speed"][0]), ylim=(0, 1.1 * curve["throughput"].max()))
top.legend(loc="upper right")

names = ["alone (b = 1)", f"in a batch of {BATCH}"]
wait = np.array([alone["TTFT"], now["TTFT"]])
total = np.array([alone["latency"], now["latency"]])
bottom.barh([1, 0], wait, 0.5, color="C1", label="prefill → first token (TTFT)")
bottom.barh([1, 0], total - wait, 0.5, left=wait, color="C0", label="decode")
for y, t in zip([1, 0], total):
    bottom.text(t, y, f"  {t:.2f} s", va="center")
bottom.set_yticks([1, 0], names)
bottom.set(title="one request from arrival to last token", xlabel="seconds since the request arrived",
           xlim=(0, 1.2 * total.max()), ylim=(-0.5, 2))
bottom.legend(loc="upper right", ncols=2)

print(f"{MODEL}, prompt {PROMPT_TOKENS}, output {OUTPUT_TOKENS} tokens; at most b = {b_max} fits in memory")
print(f"{'':<22}{'b = 1':>9}{f'b = {BATCH}':>9}" + (f"{f'best {best}':>10}" if best else "   no batch meets the SLO"))
rows = [("TTFT (ms)", "TTFT", 1000), ("TPOT (ms)", "TPOT", 1000), ("speed per user (tok/s)", "speed", 1),
        ("latency (s)", "latency", 1), ("throughput (tok/s)", "throughput", 1), ("USD per 1M tokens", "cost", 1)]
for label, key, scale in rows:
    columns = [alone, now] + ([serve(best)] if best else [])
    print(f"{label:<22}" + "".join(f"{scale * r[key]:>{9 + (i == 2)}.{0 if key == 'throughput' else 2}f}"
                                   for i, r in enumerate(columns)))
print(f"cost per 1,000 requests at b = {BATCH}: USD {now['cost'] * OUTPUT_TOKENS / 1000:.3f}"
      + ("" if BATCH <= b_max else "  (but the KV cache does not fit)"))
plt.show()
