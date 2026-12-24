"""Minimax and alpha-beta pruning on random game trees with controlled move ordering.

Every node knows its true value: the best child has exactly the parent's value (negamax), the others are worse
by 1 to 4 points. The ordering knob decides where the best child sits among its siblings.
"""
import math

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
B = 3              # branching factor (2 ... 5)
DEPTH = 4          # plies (1 ... 6)
ORDER = 1          # 0 worst first, 1 random, 2 best first in 50%, 3 in 80%, 4 perfect
TREE_SEED = 1      # "New tree" on the page adds 1

ORDER_NAMES = ["worst first", "random", "best first 50%", "best first 80%", "perfect"]
TREES = 8          # trees averaged for the work-versus-depth curve


def hash32(x, seed):
    """The page's 32-bit integer mixer: every node id and seed gives a fixed random-looking number."""
    h = (x ^ (((seed + 1) * 0x9E3779B1) & 0xFFFFFFFF)) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    h = ((h ^ (h >> 15)) * 0x2C1B3C6D) & 0xFFFFFFFF
    return h ^ (h >> 12)


def children(node_id, v, b, order):
    """Children (id, negamax value, is_best) of a node whose value for the player to move is v."""
    delta = [0] + [1 + hash32(node_id, 50 + i) % 4 for i in range(1, b)]
    shuffled = sorted(range(b), key=lambda i: hash32(node_id, 70 + i))
    rest = [i for i in shuffled if i != 0]
    if order == 0:
        idx = sorted(range(b), key=lambda i: (-delta[i], i))        # worst first, best last
    elif order == 1:
        idx = shuffled
    elif order == 4:
        idx = [0] + rest
    else:
        idx = [0] + rest if hash32(node_id, 99) / 2**32 < (0.5 if order == 2 else 0.8) else shuffled
    return [(hash32(node_id, 10 + i), -v + delta[i], i == 0) for i in idx]


def root_of(seed):
    node_id = hash32(seed, 7)
    return node_id, hash32(node_id, 3) % 7 - 3


def alphabeta(node_id, v, depth, alpha, beta, b, order, rec, path=()):
    """Negamax alpha-beta. rec counts leaves and cutoffs and lists the visited leaves (as paths)."""
    if depth == 0:
        rec["leaves"] += 1
        rec["visited"].append(path)
        return v
    best = -math.inf
    for k, (cid, cv, _) in enumerate(children(node_id, v, b, order)):
        best = max(best, -alphabeta(cid, cv, depth - 1, -beta, -alpha, b, order, rec, path + (k,)))
        alpha = max(alpha, best)
        if alpha >= beta:
            rec["cuts"] += 1
            break
    return best


def search(seed, depth, b, order):
    rec = {"leaves": 0, "cuts": 0, "visited": []}
    rid, rv = root_of(seed)
    value = alphabeta(rid, rv, depth, -math.inf, math.inf, b, order, rec)
    return value, rec


def minimal(b, d):
    return b ** math.ceil(d / 2) + b ** (d // 2) - 1


value, rec = search(TREE_SEED, DEPTH, B, ORDER)
visited = set(rec["visited"])

# work against depth, averaged over TREES random trees (as deep as stays cheap)
depths = [d for d in range(1, 9) if B**d <= 1e5]
curves = {o: [np.mean([search(1000 + t, d, B, o)[1]["leaves"] for t in range(TREES)]) for d in depths]
          for o in (0, 1, 4)}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 1, figsize=(9, 7.5), layout="constrained", height_ratios=[1.2, 1])
leaves = [tuple(int(c) for c in np.base_repr(i, B).zfill(DEPTH)) if DEPTH else () for i in range(B**DEPTH)]
xs = np.arange(B**DEPTH)
for level in range(DEPTH + 1):           # nodes of each level, centred above their leaves (children in search order)
    n, span = B**level, B ** (DEPTH - level)
    x = xs.reshape(n, span).mean(1)
    reached = {path[:level] for path in visited}
    seen = [lf[:level] in reached for lf in leaves[::span]]
    color = "C0" if level % 2 == 0 else "C1"
    ax[0].scatter(x, np.full(n, DEPTH - level), s=max(4, 160 / n**0.5),
                  c=[color if s else "0.85" for s in seen], zorder=3)
    if level:
        parent_x = np.repeat(xs.reshape(n // B, B * span).mean(1), B)
        segs = [[(px, DEPTH - level + 1), (cx, DEPTH - level)] for px, cx in zip(parent_x, x)]
        ax[0].add_collection(LineCollection(segs, colors=["0.3" if s else "0.85" for s in seen], linewidths=0.8, zorder=1))
ax[0].set(yticks=range(DEPTH + 1), yticklabels=["MAX" if (DEPTH - k) % 2 == 0 else "MIN" for k in range(DEPTH + 1)],
          xticks=[], title=f"b = {B}, d = {DEPTH}, {ORDER_NAMES[ORDER]}: {rec['leaves']} of {B**DEPTH} leaves "
                           f"(grey = pruned), root value {value}")
ax[0].grid(False)
ax[1].semilogy(depths, [B**d for d in depths], "C6", label="minimax: b^d")
for o, c in [(0, "C3"), (1, "C0"), (4, "C2")]:
    ax[1].semilogy(depths, curves[o], "o-", color=c, ms=4, label=f"alpha-beta, {ORDER_NAMES[o]}")
ax[1].semilogy(depths, [minimal(B, d) for d in depths], "--", color="k", lw=1, label="b^ceil(d/2) + b^floor(d/2) - 1")
ax[1].set(xlabel="depth d (plies)", ylabel=f"leaves evaluated (mean of {TREES} trees)")
ax[1].legend(fontsize=8)

print(f"tree seed {TREE_SEED}, b = {B}, d = {DEPTH}: root value {value}")
for o in range(5):
    v, r = search(TREE_SEED, DEPTH, B, o)
    print(f"  {ORDER_NAMES[o]:>15}: {r['leaves']:5d} leaves, {r['cuts']:4d} cutoffs, value {v}")
print(f"perfect-order minimum {minimal(B, DEPTH)}, minimax {B**DEPTH}")
d_last = depths[-1]
print(f"depth {d_last}, random order: {curves[1][-1]:.0f} leaves, effective branching factor "
      f"{curves[1][-1] ** (1 / d_last):.2f} = b^{math.log(curves[1][-1]) / d_last / math.log(B):.2f}")
plt.show()
