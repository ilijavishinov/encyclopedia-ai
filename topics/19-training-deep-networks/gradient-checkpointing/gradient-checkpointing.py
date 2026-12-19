"""Gradient checkpointing.

Simulates backpropagation through a chain of layers when only some activations
are kept, and measures peak memory against extra computing time.
"""
from functools import cache
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
KEEP = "every k-th"    # every k-th, best schedule, everything, only the input
LAYERS = 36
SEGMENT = 6            # k: layers per segment, for "every k-th"
BUDGET = 8             # activations that fit in memory, for "best schedule" (at least 2)

FORWARD, BACKWARD = 1, 2    # time of one step


@cache
def fewest_steps(length, checkpoints):
    """Fewest forward steps that make the inputs of `length` layers available from last to first.

    Returns (steps, where to put the next checkpoint). Found by dynamic programming: walk j steps, store,
    solve the right part with one checkpoint less, then the left part with all of them."""
    best = (length * (length - 1) // 2, 0)    # no checkpoint left: walk from the start every time
    if checkpoints > 1:
        for j in range(1, length):
            steps = j + fewest_steps(length - j, checkpoints - 1)[0] + fewest_steps(j, checkpoints)[0]
            best = min(best, (steps, j), key=lambda option: option[0])
    return best


class Run:
    """Executes a schedule and records every operation and the lifetime of every stored activation."""

    def __init__(self):
        self.time, self.ops, self.stored, self.lifetimes = 0, [], {}, []

    def keep(self, i):                # activation i is the output of layer i (0 = the network's input)
        self.stored.setdefault(i, self.time)

    def forward(self, layer):
        repeated = any(kind != "backward" and done == layer for kind, done, _ in self.ops)
        self.ops.append(("recomputed" if repeated else "forward", layer, self.time))
        self.time += FORWARD

    def backward(self, layer):        # needs the layer's input, which can be freed afterwards
        assert layer - 1 in self.stored, "the input of this layer is gone"
        if layer == LAYERS:
            self.forward(layer)       # the output and the loss come first
        self.ops.append(("backward", layer, self.time))
        self.time += BACKWARD
        self.lifetimes.append((layer - 1, self.stored.pop(layer - 1), self.time))


def every_kth(k):
    run, last_start = Run(), (LAYERS - 1) // k * k
    run.keep(0)
    for i in range(1, LAYERS):
        run.forward(i)
        if i % k == 0 or i > last_start:      # checkpoints, and the whole last segment
            run.keep(i)
    for start in range(last_start, -1, -k):
        end = min(start + k, LAYERS)
        for i in range(start + 1, end):       # rebuild the segment from its checkpoint
            if i not in run.stored:
                run.forward(i)
                run.keep(i)
        for layer in range(end, start, -1):
            run.backward(layer)
    return run


def best_schedule(budget):
    run = Run()
    run.keep(0)

    def solve(start, length, checkpoints):
        """Backpropagate through `length` layers after activation `start`, which is stored."""
        if length == 1:
            return run.backward(start + 1)
        _, j = fewest_steps(length, checkpoints)
        if j:
            for i in range(start + 1, start + j + 1):
                run.forward(i)
            run.keep(start + j)
            solve(start + j, length - j, checkpoints - 1)
            solve(start, j, checkpoints)
        else:
            for target in range(start + length - 1, start, -1):
                for i in range(start + 1, target + 1):
                    run.forward(i)
                run.keep(target)
                run.backward(target + 1)
            run.backward(start + 1)

    solve(0, LAYERS, min(budget - 1, LAYERS))     # one place is reserved for the activation in use
    return run


def peak_and_time(run):
    """Peak number of stored activations and extra time compared with normal training."""
    born, freed = np.array([(a, b) for _, a, b in run.lifetimes]).T
    peak = max(np.sum((born <= t) & (freed > t)) for t in born)
    return peak, run.time / (LAYERS * (FORWARD + BACKWARD)) - 1


# --- compute ------------------------------------------------------------
run = {"every k-th": lambda: every_kth(min(SEGMENT, LAYERS)), "best schedule": lambda: best_schedule(BUDGET),
       "everything": lambda: best_schedule(LAYERS + 1), "only the input": lambda: best_schedule(2)}[KEEP]()
peak, extra = peak_and_time(run)
segments = np.array([peak_and_time(every_kth(k)) for k in range(1, LAYERS + 1)])
budgets = np.arange(2, LAYERS + 1)
best = [(fewest_steps(LAYERS, m - 1)[0] + 1 + BACKWARD * LAYERS) / (3 * LAYERS) - 1 for m in budgets]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(8, 9), height_ratios=[2, 0.8, 1.5], layout="constrained")
for i, born, freed in run.lifetimes:
    ax[0].barh(i, freed - born, left=born, height=0.75, color="C6", alpha=0.3)
for kind, color in [("forward", "C0"), ("recomputed", "C1"), ("backward", "C2")]:
    steps = [(t, layer - (kind == "backward")) for what, layer, t in run.ops if what == kind]
    if steps:
        t, y = np.array(steps).T
        width = BACKWARD if kind == "backward" else FORWARD
        ax[0].barh(y, width, left=t, height=0.85, color=color, label=kind)
ax[0].set(title=f"keep {KEEP}: peak {peak} of {LAYERS} activations, {extra:+.0%} time",
          ylabel="layer", xlim=(0, run.time))
ax[0].legend(loc="upper right")

t = np.arange(run.time)
stored = [sum(born <= x < freed for _, born, freed in run.lifetimes) for x in t]
ax[1].fill_between(t, stored, step="post", color="C6", alpha=0.4)
ax[1].axhline(peak, color="k", ls="--", lw=1)
ax[1].set(xlabel="time (forward steps)", ylabel="stored", ylim=(0, LAYERS * 1.05), xlim=(0, run.time))

ax[2].plot(budgets, best, "C3", lw=2, label="best possible schedule")
ax[2].plot(*segments.T, "o", color="C6", ms=5, label="checkpoint every k layers")
ax[2].plot(peak, min(extra, 1.0), "o", ms=13, mfc="none", mec="k", label="your choice")
ax[2].set(xlabel="peak number of stored activations", ylabel="extra time", ylim=(-0.05, 1.05), xlim=(0, None))
ax[2].yaxis.set_major_formatter("{x:.0%}")
ax[2].legend()

runs = np.bincount([layer for kind, layer, _ in run.ops if kind != "backward"])
print(f"peak memory                  {peak} of {LAYERS} activations ({peak / LAYERS:.0%})")
print(f"extra time                   {extra:+.1%}")
print(f"forward steps redone         {sum(kind == 'recomputed' for kind, *_ in run.ops)}")
print(f"most forward runs of a layer {runs.max()}")
order = [layer for kind, layer, _ in run.ops if kind == "backward"]
print(f"gradients in the right order {order == list(range(LAYERS, 0, -1))}")
plt.show()
