"""Data versioning & lineage: a pipeline that knows what it has already computed.

Every dataset gets a fingerprint of its content, every step a key made from its code, its settings
and the fingerprints of its inputs. Known keys are taken from the store instead of being computed.
"""
import copy
import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
# one change per version, in any order: "new orders", "setting", "correct amount", "test order",
# "features code", "cents" (wrong unit), "back to 1" (restore version 1)
CHANGES = ["new orders", "setting", "correct amount", "test order", "cents", "back to 5"]
CONTRACT = False        # data contract: reject deliveries with an amount of 500 or more
SHOW = 5                # version drawn as a graph
SEED = 5


def fingerprint(content):
    return hashlib.sha256(json.dumps(content).encode()).hexdigest()


# --- the pipeline: real functions of their inputs -----------------------
def clean(orders, _):
    return [o for o in orders if o[2] > 0]                       # test orders have the amount -1


def dashboard(cleaned, _):
    return round(float(np.mean([o[2] for o in cleaned])), 2)


def features(cleaned, customers, code):                          # age, total (or average) per customer
    reduce = {"sum": np.sum, "mean": np.mean}[code]
    amounts = {c: [o[2] for o in cleaned if o[1] == c] or [0] for c, _ in customers}
    return [[age, round(float(reduce(amounts[c])), 2)] for c, age in customers]


def train(table, penalty):                                       # ridge regression on one feature
    age, spend = np.array(table, float).T
    slope = np.cov(age, spend, bias=True)[0, 1] * len(age) / (np.var(age) * len(age) + penalty)
    return [round(spend.mean() - slope * age.mean(), 3), round(slope, 4)]


def report(model, _):
    return f"age 40: {model[0] + 40 * model[1]:.0f}"


# name: (function, inputs, name of its setting, minutes, GB of output, position in the plot)
STEPS = {"clean": (clean, ["orders"], None, 10, 9, (1, 2)),
         "dashboard": (dashboard, ["clean"], None, 2, 0.1, (2, 2.6)),
         "features": (features, ["clean", "customers"], "code", 20, 4, (2, 1)),
         "train": (train, ["features"], "penalty", 60, 1, (3, 1)),
         "report": (report, ["train"], None, 5, 0.1, (4, 1))}
SOURCES = {"orders": (10, (0, 2)), "customers": (3, (0, 0))}

rng = np.random.default_rng(SEED)


def new_orders(state, n, unit=1):
    first = 101 + len(state["orders"])
    state["orders"] += [[first + i, int(rng.integers(1, 6)), int(rng.integers(20, 80)) * unit]
                        for i in range(n)]


def change(state, what, history):
    state = copy.deepcopy(state)
    if what.startswith("back to"):
        return copy.deepcopy(history[int(what.split()[-1]) - 1]["state"])
    if what == "new orders":
        new_orders(state, 2)
    elif what == "cents":
        new_orders(state, 3, unit=100)
    elif what == "setting":
        state["penalty"] += 10
    elif what == "features code":
        state["code"] = "mean" if state["code"] == "sum" else "sum"
    elif what == "correct amount":
        state["orders"][0][2] += 7
    elif what == "test order":                                   # changes a row that "clean" throws away
        state["orders"][4][1] = state["orders"][4][1] % 5 + 1
    return state


cache, store = {}, {}                                            # key -> output, fingerprint -> GB


def run(state):
    """Execute the steps in order, but take every known key from the cache."""
    data, ids, status, minutes = {}, {}, {}, 0
    for name, (size, _) in SOURCES.items():
        data[name], ids[name] = state[name], fingerprint(state[name])
        store[ids[name]] = size
    for name, (function, inputs, setting, cost, size, _) in STEPS.items():
        value = state.get(setting)
        key = fingerprint([name, value] + [ids[i] for i in inputs])      # the name stands for the code
        status[name] = "from the store" if key in cache else "computed"
        if key not in cache:
            cache[key] = function(*[data[i] for i in inputs], value)
            minutes += cost
        data[name], ids[name] = cache[key], fingerprint([name, cache[key]])
        store[ids[name]] = size
    return {"state": state, "ids": ids, "status": status, "minutes": minutes,
            "stored": sum(store.values()), "average": data["dashboard"], "report": data["report"]}


# --- compute ------------------------------------------------------------
state = {"orders": [], "customers": [[1, 25], [2, 34], [3, 41], [4, 52], [5, 63]],  # id, age
         "penalty": 10, "code": "sum"}
new_orders(state, 12)
for i in (4, 9):
    state["orders"][i][2] = -1
history = [run(state)]
labels = ["first run"]
for what in CHANGES:
    proposal = change(state, what, history)
    rejected = CONTRACT and any(o[2] >= 500 for o in proposal["orders"])
    state = state if rejected else proposal
    history.append(run(state))
    labels.append(what + (": rejected" if rejected else ""))

# --- draw ---------------------------------------------------------------
fig, (graph, bars) = plt.subplots(2, 1, figsize=(9, 7.5), layout="constrained", height_ratios=[1.2, 1])
version, before = history[SHOW - 1], history[SHOW - 2] if SHOW > 1 else None
place = {**{n: p for n, (_, p) in SOURCES.items()}, **{n: s[5] for n, s in STEPS.items()}}
for name, (x, y) in place.items():
    if name in SOURCES:
        fresh = before is None or before["ids"][name] != version["ids"][name]
        text = "new content" if fresh else "unchanged"
    else:
        fresh, text = version["status"][name] == "computed", version["status"][name]
        for source in STEPS[name][1]:
            start = place[source][0] + 0.4, place[source][1]
            graph.annotate("", (x - 0.4, y), start, arrowprops=dict(arrowstyle="-|>", color="0.5"))
    graph.text(x, y, f"{name}\n{version['ids'][name][:7]}\n{text}", ha="center", va="center", fontsize=9,
               bbox=dict(boxstyle="round,pad=0.5", fc="C1" if fresh else "C2", ec="none", alpha=0.35))
graph.set(xlim=(-0.5, 4.5), ylim=(-0.5, 3.1),
          title=f"version {SHOW}: {labels[SHOW - 1]} (orange = new or computed, green = known)")
graph.axis("off")

x = np.arange(1, len(history) + 1)
one_copy = sum(s for s, _ in SOURCES.values()) + sum(s[4] for s in STEPS.values())
bars.bar(x - 0.2, x * one_copy, 0.38, color="0.5", label="a full copy for every version")
bars.bar(x + 0.2, [v["stored"] for v in history], 0.38, color="C0", label="every content stored once")
bars.set_xticks(x, [f"v{i}\n{label}" for i, label in zip(x, labels)])
bars.set(ylabel="stored, GB")
bars.legend()

print(f"{'version':<26}{'minutes':>8}{'GB':>7}{'average order':>15}   report")
for i, (v, label) in enumerate(zip(history, labels), 1):
    print(f"v{i} {label:<23}{v['minutes']:>8}{v['stored']:>7.0f}{v['average']:>15.2f}   {v['report']}")
print(f"everything from scratch each time: {97 * len(history)} minutes and {one_copy * len(history):.0f} GB")
plt.show()
