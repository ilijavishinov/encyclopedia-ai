"""Integer programming: branch-and-bound.

Finds the best whole-number point in a polygon: solve the easy problem without
the whole-number rule, split on a fractional variable, and discard every branch
whose optimistic bound cannot beat the best whole-number solution so far.
"""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PROBLEM = "two constraints"  # two constraints, thin sliver, three constraints
ANGLE = 58                   # objective: maximise cos(angle)*x1 + sin(angle)*x2, in degrees (0 to 90)
NODE_ORDER = "depth-first"   # depth-first (up-branch first), best bound first

PROBLEMS = {                 # name: (A, b, size of the plot); the page starts them at 58, 80 and 35 degrees
    "two constraints": ([[1, 1], [5, 9]], [6, 45], 7),
    "thin sliver": ([[1, -1], [-8, 10]], [-0.5, 13], 6),
    "three constraints": ([[3, 2], [-1, 2], [2, -1]], [17.5, 7.5, 6.3], 7),
}
A, b, SIZE = (np.array(v) for v in PROBLEMS[PROBLEM])
c = np.array([np.cos(np.radians(ANGLE)), np.sin(np.radians(ANGLE))])


def solve_lp(low, high):
    """LP relaxation of one node: best corner of {A x <= b, low <= x <= high}. None if the region is empty."""
    G, h = np.vstack([A, -np.eye(2), np.eye(2)]), np.r_[b, -low, high]
    pairs = [[i, j] for i, j in combinations(range(len(h)), 2) if abs(np.linalg.det(G[[i, j]])) > 1e-12]
    crossings = [np.linalg.solve(G[p], h[p]) for p in pairs]
    corners = [x for x in crossings if (G @ x <= h + 1e-9).all()]
    if not corners:
        return None
    best = max(corners, key=lambda x: round(c @ x, 9)) + 0.0
    middle = np.mean(corners, axis=0)
    corners.sort(key=lambda x: np.arctan2(*(x - middle)[::-1]))      # in angular order, for drawing
    return {"x": best, "value": c @ best, "polygon": np.array(corners)}


def branch_and_bound():
    """Returns all nodes of the search tree in order of creation, the best integer point and the LP count."""
    nodes = [dict(low=np.zeros(2), high=np.full(2, SIZE + 3.0), depth=0, parent=None, label="", bound=np.inf,
                  status="open", lp=None)]
    open_nodes, incumbent, solved = [0], None, 0
    while open_nodes:
        if NODE_ORDER == "depth-first":
            i = open_nodes.pop()                                     # the node created last
        else:
            i = max(open_nodes, key=lambda k: nodes[k]["bound"])     # the most promising node
            open_nodes.remove(i)
        node = nodes[i]
        node["lp"] = lp = solve_lp(node["low"], node["high"])
        solved += 1
        if lp is None:
            node["status"] = "infeasible"
            continue
        if incumbent is not None and lp["value"] <= c @ incumbent + 1e-9:
            node["status"] = "pruned by bound"                       # nothing below can beat the incumbent
            continue
        fraction = abs(lp["x"] - lp["x"].round())
        if fraction.max() < 1e-6:
            node["status"], incumbent = "integer", lp["x"].round() + 0.0
            for k in open_nodes:                                     # it may also prune waiting nodes
                if nodes[k]["bound"] <= c @ incumbent + 1e-9:
                    nodes[k]["status"] = "pruned by bound"
            open_nodes = [k for k in open_nodes if nodes[k]["status"] == "open"]
            continue
        node["status"] = "branched"
        j = int(fraction[0] <= fraction[1])                          # split on the most fractional variable
        down, up = np.floor(lp["x"][j]), np.ceil(lp["x"][j])
        for key, limit, sign in [("high", down, "≤"), ("low", up, "≥")]:
            child = dict(node, depth=node["depth"] + 1, parent=i, label=f"$x_{j + 1}$ {sign} {limit:.0f}",
                         bound=lp["value"], status="open", lp=None)
            child[key] = node[key].copy()
            child[key][j] = limit
            open_nodes.append(len(nodes))
            nodes.append(child)
    return nodes, incumbent, solved


def tree_positions(nodes):
    """Leaves side by side, every parent centred above its children."""
    position, next_leaf = {}, iter(range(len(nodes)))

    def place(i):
        children = [k for k, node in enumerate(nodes) if node["parent"] == i]
        position[i] = np.mean([place(k) for k in children]) if children else next(next_leaf)
        return position[i]
    place(0)
    return position


# --- compute ------------------------------------------------------------
nodes, incumbent, solved = branch_and_bound()
root = nodes[0]["lp"]
rounded = root["x"].round() + 0.0

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5.8), width_ratios=[1, 1.2], layout="constrained")
left.fill(*root["polygon"].T, color="C0", alpha=0.15, label="LP relaxation")
for node in nodes:
    if node["lp"] and node["status"] != "branched":                  # the regions at the ends of the tree
        left.fill(*node["lp"]["polygon"].T, facecolor="none", edgecolor="C0", ls="--")
grid = np.stack(np.meshgrid(np.arange(SIZE + 1), np.arange(SIZE + 1)), -1).reshape(-1, 2)
feasible = (grid @ A.T <= b + 1e-9).all(1)
left.plot(*grid[~feasible].T, ".", color="0.8")
left.plot(*grid[feasible].T, "k.", ms=9, label="feasible integer points")
across = 10 * np.array([-c[1], c[0]])
left.plot(*np.c_[root["x"] - across, root["x"] + across], color="C1", ls=":")
left.quiver(*root["x"], *(0.9 * c), color="C1", angles="xy", scale_units="xy", scale=1, width=0.008)
left.plot(*root["x"], "o", color="C1", ms=9, label="LP optimum and objective direction")
left.plot(*incumbent, "*", color="C2", ms=17, label="best integer point")
left.set(title=f"{PROBLEM}, objective at {ANGLE}° (dashed: final regions)", xlabel="$x_1$", ylabel="$x_2$",
         aspect="equal", xlim=(-0.4, SIZE + 0.4), ylim=(-0.4, SIZE + 1.9))
left.legend(loc="upper right")
left.grid(False)

COLORS = {"branched": "C0", "integer": "C2", "pruned by bound": "C3", "infeasible": "C7"}
position = tree_positions(nodes)
for i, node in enumerate(nodes):
    if node["parent"] is not None:
        px, x = position[node["parent"]], position[i]
        right.plot([px, x], [1 - node["depth"], -node["depth"]], color="0.8", zorder=1)
        right.text((px + x) / 2, 0.5 - node["depth"], node["label"], ha="center", va="center", fontsize=8.5,
                   bbox=dict(facecolor="white", edgecolor="none", pad=1))
    right.scatter(position[i], -node["depth"], s=90, color=COLORS[node["status"]], zorder=2)
    if node["lp"]:
        right.annotate(f"{node['lp']['value']:.2f}", (position[i], -node["depth"]), (9, 5),
                       textcoords="offset points", fontsize=9, fontweight="bold")
for status, color in COLORS.items():
    right.scatter([], [], s=60, color=color, label=status)
right.set(title=f"search tree ({NODE_ORDER}), numbers = LP value of the node", xticks=[], yticks=[],
          xlim=(-0.6, max(position.values()) + 0.8), ylim=(-max(n["depth"] for n in nodes) - 0.4, 0.5))
right.spines[:].set_visible(False)
right.legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncols=4)

is_feasible = (A @ rounded <= b + 1e-9).all()
print(f"LP optimum at the root   ({root['x'][0]:.3f}, {root['x'][1]:.3f}), value {root['value']:.3f}")
print(f"rounded LP point         {tuple(map(int, rounded))}, {'feasible' if is_feasible else 'infeasible'}")
print(f"best integer point       {tuple(map(int, incumbent))}, value {c @ incumbent:.3f} (proved optimal)")
print(f"LPs solved               {solved} ({NODE_ORDER}), tree of {len(nodes)} nodes")
plt.show()
