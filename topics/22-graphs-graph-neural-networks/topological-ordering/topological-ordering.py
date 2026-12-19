"""DAGs & topological ordering.

Orders the tasks of a project with Kahn's algorithm, finds the critical path, and
schedules the tasks on a few workers.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PROJECT = "pipeline"   # pipeline, graham
RULE = "chain"         # which ready task first: chain (longest remaining chain), list, short
WORKERS = 2
FEEDBACK = False       # add the arrow that closes a circle

PROJECTS = {           # name: {task: (duration, requirements)}, feedback arrow
    "pipeline": ({"ingest": (2, []), "clean": (3, ["ingest"]), "split": (1, ["clean"]),
                  "EDA": (4, ["clean"]),
                  "features": (4, ["split"]), "baseline": (4, ["features"]), "tune": (6, ["features"]),
                  "train": (3, ["tune"]), "docs": (5, ["EDA"]), "evaluate": (1, ["train", "baseline"]),
                  "monitoring": (6, ["features"]), "deploy": (1, ["evaluate", "monitoring", "docs"])},
                 ("evaluate", "features")),
    "graham": ({"T1": (3, []), "T2": (2, []), "T3": (2, []), "T4": (2, []), "T5": (4, ["T4"]), "T6": (4, ["T4"]),
                "T7": (4, ["T4"]), "T8": (4, ["T4"]), "T9": (9, ["T1"])}, ("T8", "T4")),
}


def kahn(needs):
    """Topological order. Shorter than the task list if there is a circle."""
    missing = {v: len(reqs) for v, reqs in needs.items()}
    ready = [v for v in needs if missing[v] == 0]
    order = []
    while ready:
        u = ready.pop(0)
        order.append(u)
        for v in needs:
            if u in needs[v]:
                missing[v] -= 1
                if missing[v] == 0:
                    ready.append(v)
    return order


def critical_path(order, needs, duration):
    """Earliest starts (forward pass), latest finishes (backward pass), shortest possible project time."""
    start = {}
    for v in order:
        start[v] = max((start[u] + duration[u] for u in needs[v]), default=0)
    end = max(start[v] + duration[v] for v in order)
    latest = {}
    for v in reversed(order):
        latest[v] = min((latest[s] - duration[s] for s in order if v in needs[s]), default=end)
    return start, latest, end


def schedule(needs, duration, priority):
    """Whenever a worker is free, start the ready task with the smallest priority number."""
    free, start, worker, now = [0] * WORKERS, {}, {}, 0
    while len(start) < len(needs):
        for w in range(WORKERS):
            ready = [v for v in needs if v not in start
                     and all(u in start and start[u] + duration[u] <= now for u in needs[v])]
            if free[w] <= now and ready:
                v = min(ready, key=priority)
                start[v], worker[v], free[w] = now, w, now + duration[v]
        now = min((start[v] + duration[v] for v in start if start[v] + duration[v] > now), default=now)
    return start, worker, max(start[v] + duration[v] for v in start)


def count_orders(needs):
    """Number of valid orders, built up over all sets of finished tasks."""
    tasks = list(needs)
    need = [sum(1 << tasks.index(u) for u in needs[v]) for v in tasks]
    ways = [1] + [0] * (2 ** len(tasks) - 1)
    for done in range(len(ways)):
        for i in range(len(tasks)):
            if ways[done] and not done >> i & 1 and need[i] & done == need[i]:
                ways[done | 1 << i] += ways[done]
    return ways[-1]


# --- compute ------------------------------------------------------------
tasks, (late, early) = PROJECTS[PROJECT]
duration = {v: t for v, (t, _) in tasks.items()}
needs = {v: list(reqs) for v, (_, reqs) in tasks.items()}
plain_order = kahn(needs)
if FEEDBACK:
    needs[early].append(late)
order = kahn(needs)
stuck = [v for v in tasks if v not in order]

# --- draw the graph -----------------------------------------------------
level = {}
for v in plain_order:                         # column = longest chain of requirements
    level[v] = max((level[u] + 1 for u in tasks[v][1]), default=0)
columns = [[v for v in tasks if level[v] == k] for k in range(max(level.values()) + 1)]
xy = {v: (k, (len(c) - 1) / 2 - i) for k, c in enumerate(columns) for i, v in enumerate(c)}

fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 7.5), height_ratios=[1.5, 1], layout="constrained")
if stuck:
    critical = []
else:
    earliest, latest, shortest = critical_path(order, needs, duration)
    slack = {v: latest[v] - duration[v] - earliest[v] for v in order}
    critical = [v for v in order if slack[v] == 0]
for v in needs:
    for u in needs[v]:
        closing = FEEDBACK and (u, v) == (late, early)
        on_path = u in critical and v in critical and earliest[u] + duration[u] == earliest[v]
        color = "C7" if closing else "C1" if on_path else "0.5"
        top.annotate("", xy[v], xy[u], arrowprops=dict(
            arrowstyle="-|>", color=color, lw=2.5 if closing or on_path else 1.2, shrinkA=24, shrinkB=24,
            connectionstyle="arc3,rad=-0.45" if closing else "arc3,rad=0"))
for v, (x, y) in xy.items():
    color = "C7" if v in stuck else "C1" if v in critical else "C0"
    top.text(x, y, f"{v}\n{duration[v]}", ha="center", va="center", color="w", fontsize=9,
             bbox=dict(boxstyle="round,pad=0.45", fc=color, ec="none"))
half = max(map(len, columns)) / 2
top.set(xlim=(-0.6, len(columns) - 0.4), ylim=(-half - 0.2, half + 0.1))
top.set_title("stuck: red tasks are on the circle or behind it" if stuck else f"critical path (orange): {shortest}")
top.axis("off")

# --- draw the schedule, print the readouts ------------------------------
print(f"order           {' > '.join(order) or '(nothing can start)'}")
if stuck:
    bottom.text(0.5, 0.5, "no schedule: a circle has no first task", ha="center", transform=bottom.transAxes)
    bottom.axis("off")
    print(f"stuck           {len(stuck)} of {len(tasks)} tasks: {', '.join(stuck)}")
else:
    position = {v: i for i, v in enumerate(tasks)}
    rules = {"chain": lambda v: (latest[v] - duration[v], position[v]), "list": position.get,
             "short": lambda v: (duration[v], position[v])}
    start, worker, finish = schedule(needs, duration, rules[RULE])
    work = sum(duration.values())
    for v in tasks:
        bottom.barh(worker[v], duration[v], left=start[v], height=0.8, color="C1" if v in critical else "C0", ec="w")
        bottom.text(start[v] + duration[v] / 2, worker[v], v, ha="center", va="center", color="w",
                    fontsize=8.5, rotation=90 if duration[v] < 2 else 0)
    limit = work / WORKERS + (1 - 1 / WORKERS) * shortest
    bottom.axvline(max(shortest, work / WORKERS), color="C5", ls="--", label="no plan can be faster")
    bottom.axvline(limit, color="C6", ls=":", label="Graham's limit")
    bottom.set(title=f"schedule with {WORKERS} worker(s): finished at {finish}", xlabel="time",
               ylim=(WORKERS - 0.4, -0.6))
    bottom.set_yticks(range(WORKERS), [f"worker {w + 1}" for w in range(WORKERS)])
    bottom.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2)
    print(f"critical path   {shortest}: {' > '.join(critical)}")
    print(f"finish          {finish} with {WORKERS} worker(s); total work {work}, Graham's limit {limit:g}")
    print(f"slack           {', '.join(f'{v} {s}' for v, s in slack.items() if s)}")
    print(f"valid orders    {count_orders(needs):,}")
plt.show()
