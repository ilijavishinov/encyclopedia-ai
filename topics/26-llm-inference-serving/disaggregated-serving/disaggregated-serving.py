"""Disaggregated serving & MoE expert parallel inference.

Simulates four GPUs that read prompts and write answers, either sharing the work
or split into two groups. Then spreads the experts of a model over eight GPUs.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PROMPT = 4000             # average prompt length in tokens
LIMIT_FIRST = 500         # latest first token, in milliseconds
LIMIT_TOKEN = 15          # longest average time per further token, in milliseconds
NETWORK = 50e9            # bytes per second between two GPUs
RATE = 12                 # requests per second in the timeline
SKEW = 0.8                # how unequal the popularity of the experts is, 0 = equal
SPARE = 1                 # spare slots for copies per GPU
SEED = 4

BANDWIDTH, FLOPS = 3.35e12, 0.5 * 989e12         # H100; we assume that half of the peak is reached
WEIGHT_BYTES = WEIGHT_FLOP = 16e9                # 8 billion weights with 2 bytes and 2 calculations per token
KV_BYTES = 131072                                # per cached token
SYSTEMS = {"all 4 GPUs do both": 0, "1 prefill + 3 decode": 1, "2 prefill + 2 decode": 2,
           "3 prefill + 1 decode": 3}


def pass_time(tokens, cached=0):
    """Seconds for one pass through the model: fetch or calculate, whichever takes longer."""
    return max((WEIGHT_BYTES + cached * KV_BYTES) / BANDWIDTH, WEIGHT_FLOP * tokens / FLOPS)


class Request:
    def __init__(self, arrival, prompt, output):
        self.arrival, self.prompt, self.output = arrival, prompt, output
        self.ready, self.left = arrival, output - 1           # ready = may be processed from this time on


class Gpu:
    def __init__(self, number, role):
        self.number, self.role = number, role
        self.time, self.load, self.waiting, self.running = 0.0, 0.0, [], []

    def next_start(self):
        if any(r.ready <= self.time for r in self.running):
            return self.time
        return max(self.time, min([r.ready for r in self.waiting[:1] + self.running], default=np.inf))


def simulate(n_prefill, rate, n=100):
    """Returns first-token times and times per token (ms), and a log of all passes."""
    rng = np.random.default_rng(SEED)
    arrivals = np.cumsum(rng.exponential(1 / rate, n))
    sizes = np.exp(0.5 * rng.normal(size=(n, 2)) - 0.125) * [PROMPT, 200]
    requests = [Request(t, max(100, int(p)), max(20, int(o))) for t, (p, o) in zip(arrivals, sizes)]
    roles = ["both"] * 4 if n_prefill == 0 else ["prefill"] * n_prefill + ["decode"] * (4 - n_prefill)
    gpus = [Gpu(i, role) for i, role in enumerate(roles)]
    readers, writers = [g for g in gpus if g.role != "decode"], [g for g in gpus if g.role == "decode"]
    coming, unfinished, log = requests[:], n, []
    while unfinished:
        begin, i = min((g.next_start(), g.number) for g in gpus)    # the GPU that can start first does a pass
        gpu = gpus[i]
        if coming and coming[0].arrival <= begin:
            r, gpu = coming.pop(0), min(readers, key=lambda g: g.load)
            gpu.waiting.append(r)
            gpu.load += r.prompt + (2 * r.output if gpu.role == "both" else 0)
            continue
        gpu.time = begin
        if gpu.waiting and gpu.waiting[0].ready <= gpu.time:  # prompts go first and interrupt the writing
            r = gpu.waiting.pop(0)
            gpu.time += pass_time(r.prompt)
            r.first = r.ready = gpu.time
            log.append((gpu.number, begin, gpu.time, 0))
            if gpu.role == "both":
                gpu.running.append(r)
            else:                                             # send the KV cache to the emptiest decode GPU
                gpu.load -= r.prompt
                r.ready += r.prompt * KV_BYTES / NETWORK
                writer = min(writers, key=lambda g: g.load)
                writer.load += 1
                writer.running.append(r)
            continue
        active = [r for r in gpu.running if r.ready <= gpu.time]
        gpu.time += pass_time(len(active), sum(r.prompt + r.output - r.left for r in active))
        log.append((gpu.number, begin, gpu.time, len(active)))
        for r in active:
            r.left -= 1
            if r.left == 0:
                r.end = gpu.time
                unfinished -= 1
                gpu.running.remove(r)
                gpu.load -= r.prompt + 2 * r.output if gpu.role == "both" else 1
    measured = requests[int(0.15 * n):]                       # skip the start, when the GPUs are still empty
    first = np.array([r.first - r.arrival for r in measured]) * 1e3
    token = np.array([(r.end - r.first) / (r.output - 1) for r in measured]) * 1e3
    return first, token, log


def share_in_time(first, token):
    return np.mean((first <= LIMIT_FIRST) & (token <= LIMIT_TOKEN))


def place_experts(popularity, spare, gpus=8):
    """Copy the busiest experts, then give each copy, heaviest first, to the least loaded GPU with room."""
    copies = np.ones(len(popularity), int)
    for _ in range(spare * gpus):
        copies[np.where(copies < gpus, popularity / copies, 0).argmax()] += 1
    load, content = np.zeros(gpus), [[] for _ in range(gpus)]
    heaviest_first = np.argsort(-popularity / copies, kind="stable")
    for e in np.repeat(heaviest_first, copies[heaviest_first]):
        free = [g for g in range(gpus) if len(content[g]) < len(popularity) // gpus + spare]
        free = [g for g in free if e not in content[g]] or free       # two copies on one GPU would be useless
        g = min(free, key=lambda g: load[g])
        content[g].append(e)
        load[g] += popularity[e] / copies[e]
    return load


# --- compute ------------------------------------------------------------
rates = np.arange(2, 25, 2)
curves = {name: np.array([share_in_time(*simulate(k, r)[:2]) for r in rates]) for name, k in SYSTEMS.items()}
popularity = 1 / np.random.default_rng(12).permutation(np.arange(1, 33)) ** SKEW
popularity /= popularity.sum()
loads = {"as numbered": popularity.reshape(8, 4).sum(1), "balanced by load": place_experts(popularity, 0),
         f"balanced, {SPARE} spare slot(s) per GPU": place_experts(popularity, SPARE)}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["shared", "split"], ["goodput", "goodput"], ["experts", "experts"]],
                             figsize=(9.5, 9), layout="constrained")
for key, name in [("shared", "all 4 GPUs do both"), ("split", "3 prefill + 1 decode")]:
    log, start = simulate(SYSTEMS[name], RATE)[2], 50 / RATE
    for number, begin, end, users in log:
        if end < start or begin > start + 0.7:
            continue
        ax[key].barh(number, (end - begin) * 1e3, left=(begin - start) * 1e3, height=0.8, edgecolor="white",
                     lw=0.4, color="C0" if users else "C1", alpha=min(1, 0.3 + users / 60) if users else 1)
    ax[key].set(title=f"{name}: reading (orange), writing (blue)", xlabel="time (ms)", ylabel="GPU",
                xlim=(0, 700), yticks=range(4), ylim=(3.5, -0.5))
    ax[key].grid(False)
for (name, share), color in zip(curves.items(), ["C7", "C3", "C2", "C0"]):
    ax["goodput"].plot(rates, share, "o-", ms=4, color=color, label=name)
ax["goodput"].axhline(0.9, color="k", ls="--", lw=1)
ax["goodput"].set(title=f"first token within {LIMIT_FIRST} ms and at most {LIMIT_TOKEN} ms per token",
                  xlabel="requests per second", ylabel="share of requests", ylim=(0, 1.05))
ax["goodput"].legend()
for i, (name, load) in enumerate(loads.items()):
    ax["experts"].bar(np.arange(8) + 0.27 * (i - 1), load, 0.25, color=["0.7", "C0", "C2"][i],
                      label=f"{name}: efficiency {load.mean() / load.max():.0%}")
ax["experts"].axhline(1 / 8, color="k", ls="--", lw=1)
ax["experts"].set(title="mixture of experts: the busiest GPU sets the pace", xlabel="GPU",
                  ylabel="share of all tokens", xticks=range(8), xticklabels=range(1, 9))
ax["experts"].legend()

for name, k in SYSTEMS.items():
    first, token, _ = simulate(k, RATE)
    enough = curves[name] >= 0.9
    highest = rates[:enough.argmin()].max(initial=0) if not enough.all() else rates[-1]
    print(f"{name:<22} at {RATE}/s: 90% within {np.quantile(first, 0.9):5.0f} ms "
          f"and {np.quantile(token, 0.9):4.1f} ms/token; goal met up to {highest} requests/s")
for name, load in loads.items():
    print(f"experts {name:<36} efficiency {load.mean() / load.max():.0%}")
plt.show()
