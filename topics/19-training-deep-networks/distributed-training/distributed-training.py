"""Data, tensor, pipeline and expert parallelism.

A simple cost model of one training step of a large transformer: how long it
takes and how much memory each GPU needs, for any way of splitting the work.
"""
from itertools import product
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MODEL = "70B"           # 7B, 70B, 405B, 400B experts
LINK_SPEED = 100        # GB/s between GPUs
DATA_COPIES = 2         # D
TENSOR_SLICES = 4       # T
PIPELINE_STAGES = 4     # P
MICRO_BATCHES = 4       # M
SHARDED = False         # ZeRO-3 / FSDP: every copy stores only its share

GPU_SPEED = 4e14        # useful operations per second
GPU_MEMORY = 80e9       # bytes
SEQUENCES, LENGTH = 128, 4096

# parameters, layers, width, share of weights outside the experts, share of experts used per token
MODELS = {"7B": (7e9, 32, 4096, 1, 0), "70B": (70e9, 80, 8192, 1, 0),
          "405B": (405e9, 126, 16384, 1, 0), "400B experts": (400e9, 60, 7168, 0.1, 1 / 16)}


def pipeline(stages, micro, forward, hop):
    """Start times of the 'one forward, one backward' schedule; a backward step takes twice as long."""
    todo = []
    for s in range(stages):
        warm_up = min(micro, stages - s)
        steps = [("F", m) for m in range(warm_up)]
        for m in range(micro):
            steps.append(("B", m))
            if warm_up + m < micro:
                steps.append(("F", warm_up + m))
        todo.append(steps)
    end, free, ops = {}, [0.0] * stages, []
    while any(todo):
        for s in range(stages):
            while todo[s]:
                kind, m = todo[s][0]
                if kind == "F":
                    before = ("F", m, s - 1) if s > 0 else None
                else:
                    before = ("B", m, s + 1) if s < stages - 1 else ("F", m, s)
                if before and before not in end:
                    break                              # wait for the neighbouring stage
                travel = hop if before and before[2] != s else 0
                start = max(free[s], end[before] + travel if before else 0)
                free[s] = end[kind, m, s] = start + forward[kind]
                ops.append((kind, m, s, start))
                todo[s].pop(0)
    return ops, max(free)


def plan(model, copies, slices, stages, micro, sharded, link=LINK_SPEED):
    """Time (s) and memory (bytes) of one training step."""
    n_params, layers, width, shared, active = MODELS[model]
    link = link * 1e9
    used = n_params * (shared + (1 - shared) * active)             # weights that touch one token
    tokens = SEQUENCES * LENGTH / (copies * micro)                 # per copy and micro-batch
    vector = tokens * width * 2                                    # bytes of one 16-bit activation
    ring = lambda size, n: 2 * size * (n - 1) / n / link           # all-reduce among n GPUs

    compute = 2 * used * tokens / (stages * slices) / GPU_SPEED    # one forward step
    talk = layers / stages * 2 * ring(vector, slices)
    if shared < 1:                                                 # tokens travel to the experts and back
        talk += layers / stages * 2 * vector / slices * (copies - 1) / copies / link
    hop = vector / slices / link if stages > 1 else 0
    ops, body = pipeline(stages, micro, {"F": compute + talk, "B": 2 * compute + talk}, hop)
    sync = ring(2 * n_params * shared / (slices * stages), copies) * (1.5 if sharded else 1)

    stored = n_params * (shared / (copies if sharded else 1) + (1 - shared) / copies) / (slices * stages)
    memory = np.array([4 * stored, 12 * stored, vector * min(micro, stages) * layers / stages / slices])
    ideal = 6 * used * SEQUENCES * LENGTH / GPU_SPEED
    return {"time": body + sync, "body": body, "compute": compute, "talk": talk, "sync": sync,
            "ops": ops, "memory": memory, "speedup": ideal / (body + sync)}


def fastest(model, gpus):
    """Try every split of this many GPUs into powers of two; None if nothing fits."""
    powers = 2 ** np.arange(6)
    choices = product(powers, powers[:5], powers[:5], powers, [False, True])
    options = [(D, T, P, M, z) for D, T, P, M, z in choices
               if D * T * P == gpus and D * M <= SEQUENCES and (D > 1 or not z)]
    plans = [(plan(model, *option), option) for option in options]
    plans = [p for p in plans if p[0]["memory"].sum() <= GPU_MEMORY]
    return min(plans, key=lambda p: p[0]["time"], default=None)


# --- compute ------------------------------------------------------------
split = (DATA_COPIES, TENSOR_SLICES, PIPELINE_STAGES, MICRO_BATCHES, SHARDED and DATA_COPIES > 1)
step = plan(MODEL, *split)
gpus = DATA_COPIES * TENSOR_SLICES * PIPELINE_STAGES
sizes = 2 ** np.arange(5)
single = {"data copies (sharded)": [plan(MODEL, n, 1, 1, 1, n > 1)["speedup"] for n in sizes],
          "tensor slices": [plan(MODEL, 1, n, 1, 1, False)["speedup"] for n in sizes],
          "pipeline stages, 4 micro-batches": [plan(MODEL, 1, 1, n, 4, False)["speedup"] for n in sizes],
          "pipeline stages, 32 micro-batches": [plan(MODEL, 1, 1, n, 32, False)["speedup"] for n in sizes]}

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplot_mosaic([["time", "time"], ["memory", "scaling"]],
                               figsize=(9, 6.5), layout="constrained")
ax = axes["time"]
for kind, m, s, start in step["ops"]:
    work = step["compute"] * (2 if kind == "B" else 1)
    ax.barh(s + 1, work, left=start, height=0.8, color="C2" if kind == "B" else "C0", edgecolor="w", lw=0.5)
    ax.barh(s + 1, step["talk"], left=start + work, height=0.8, color="C1")
ax.axvspan(step["body"], step["time"], color="C6", label="exchange between copies")
for color, label in [("C0", "forward"), ("C2", "backward"), ("C1", "exchange between slices or experts")]:
    ax.barh(1, 0, color=color, label=label)
ax.invert_yaxis()
names = ", ".join(f"{name}={value}" for name, value in zip(["D", "T", "P", "M", "sharded"], split))
ax.set(title=f"{MODEL} on {gpus} GPUs: {names}",
       xlabel="time within one step (s)", ylabel="pipeline stage", yticks=range(1, PIPELINE_STAGES + 1))
ax.legend(loc="upper center", ncols=4, bbox_to_anchor=(0.5, -0.2), fontsize=8, frameon=False)

axes["memory"].bar(["weights +\ngradients", "optimizer\nstate", "activations", "total"],
                   [*step["memory"] / 1e9, step["memory"].sum() / 1e9], color=["C3", "C4", "0.5", "k"])
axes["memory"].axhline(GPU_MEMORY / 1e9, color="C7", ls="--", label="memory of one GPU")
axes["memory"].set(title="memory per GPU", ylabel="GB")
axes["memory"].legend()
for label, values in single.items():
    axes["scaling"].plot(sizes, values, "o-", label=label)
axes["scaling"].plot(sizes, sizes, "k:", label="ideal")
axes["scaling"].set(title="one kind of split only", xlabel="GPUs", ylabel="speed-up",
                    xscale="log", yscale="log", xticks=sizes, xticklabels=sizes,
                    yticks=sizes, yticklabels=sizes)
axes["scaling"].minorticks_off()
axes["scaling"].legend(fontsize=8)

total = step["memory"].sum()
busy = 3 * step["compute"] * MICRO_BATCHES
talking = 2 * step["talk"] * MICRO_BATCHES + step["sync"]
print(f"time per step     {step['time']:.1f} s, speed-up {step['speedup']:.1f} on {gpus} GPUs")
print(f"memory per GPU    {total / 1e9:.0f} GB, {'fits' if total <= GPU_MEMORY else 'does NOT fit'}")
print(f"exchange {talking / step['time']:.0%}, waiting {max(0, 1 - (busy + talking) / step['time']):.0%}")
best = fastest(MODEL, gpus)
print(f"fastest split     " + ("none fits" if best is None else
      f"{best[0]['time']:.1f} s with D, T, P, M, sharded = {', '.join(str(x) for x in best[1])}"))
plt.show()
