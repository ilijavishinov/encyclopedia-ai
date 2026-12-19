"""Prefix caching & prompt caching.

Keeps the KV cache of earlier prompts in a tree, reuses common beginnings, and
deletes the ends that were not used for the longest time when memory is full.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
WORKLOAD = "chat"          # chat, document, rag (best match first) or rag sorted (fixed order)
CACHE_SIZE = 32768         # tokens
TIME_STAMP = False         # put a time stamp at the top of every prompt
SEED = 1
REQUESTS = 60
SHOW = 30                  # draw the tree after this many requests

MS_PER_TOKEN = 2 * 8e9 / (0.5 * 989e12) * 1e3     # prefill time of an 8B model on one H100, estimated
WRITE_PRICE, READ_PRICE = 1.25, 0.1               # relative to the normal price of an input token


def make_requests(rng):
    """A prompt is a list of pieces (name, length). Equal names mean equal text."""
    counter = iter(range(10**6))

    def piece(kind, low, high):
        return f"{kind} {next(counter)}", int(rng.integers(low, high + 1))

    instructions = ("instructions", 1500 if WORKLOAD == "chat" else 600)
    documents = [(f"document {i}", int(rng.integers(500, 1201))) for i in range(12)]
    popularity = 1 / np.arange(1, 13)
    history = [[] for _ in range(6)]
    for i in range(REQUESTS):
        if WORKLOAD == "chat":
            chat = history[rng.integers(6)]
            chat.append(piece("question", 40, 160))
            prompt, answer = [instructions, *chat], piece("answer", 100, 400)
            chat.append(answer)
        else:
            chosen = rng.choice(12, 4, replace=False, p=popularity / popularity.sum())
            if WORKLOAD == "rag sorted":
                chosen = np.sort(chosen)
            middle = [("document", 8000)] if WORKLOAD == "document" else [documents[d] for d in chosen]
            prompt, answer = [instructions, *middle, piece("question", 20, 80)], piece("answer", 50, 250)
        yield ([(f"time {i}", 20)] if TIME_STAMP else []) + prompt, answer


class Node:
    def __init__(self, length=0, parent=None):
        self.length, self.parent, self.children, self.last_used = length, parent, {}, 0

    def walk(self):
        for child in self.children.values():
            yield child
            yield from child.walk()


def serve(requests, cache_size):
    """Returns the tree, (prompt tokens, reused tokens) per request and the pieces of the last request."""
    root, stats, size, status = Node(), [], 0, {}
    for now, (prompt, answer) in enumerate(requests, 1):
        node, reused, status = root, 0, {}
        for name, length in [*prompt, answer]:
            if name in node.children:                  # same beginning: reuse
                node = node.children[name]
                reused += length
                status[node] = "reused"
            else:                                      # texts part ways: compute and store
                node.children[name] = Node(length, node)
                node = node.children[name]
                size += length
                status[node] = "new"
            node.last_used = now
        while size > cache_size:                       # delete the end that was unused for the longest time
            victim = min((n for n in root.walk() if not n.children), key=lambda n: n.last_used)
            name = next(k for k, v in victim.parent.children.items() if v is victim)
            del victim.parent.children[name]
            size -= victim.length
        stats.append((sum(length for _, length in prompt), reused))
    return root, np.array(stats), status


def draw_tree(ax, node, start, top, status):
    """Each piece is a rectangle: width = tokens, height = number of branches that run through it."""
    height = 0
    for child in node.children.values():
        h = draw_tree(ax, child, start + child.length, top + height, status)
        color = {"reused": "C2", "new": "C1"}.get(status.get(child), "#a9cbf0")
        ax.barh(top + height, child.length, h, left=start, align="edge", color=color, edgecolor="white",
                lw=0.8)
        height += h
    return max(height, 1)


# --- compute ------------------------------------------------------------
requests = list(make_requests(np.random.default_rng(SEED)))
tree, _, status = serve(requests[:SHOW], CACHE_SIZE)
total, reused = serve(requests, CACHE_SIZE)[1].T
hit_rate = reused.sum() / total.sum()
sizes = 2 ** np.arange(11, 17.1, 0.25)
hit_rates = [np.divide(*serve(requests, s)[1].sum(0)[::-1]) for s in sizes]

# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(9, 8.5), height_ratios=[1.6, 1, 1],
                                          layout="constrained")
draw_tree(top, tree, 0, 0, status)
top.invert_yaxis()
top.set(title=f"cached text after {SHOW} requests (last request: green = reused, orange = new)",
        xlabel="position in the text (tokens)", yticks=[])
top.grid(False)
number = np.arange(1, REQUESTS + 1)
middle.bar(number, reused, color="C2", label="reused from the cache")
middle.bar(number, total - reused, bottom=reused, color="C1", label="computed")
middle.set(xlabel="request", ylabel="prompt tokens")
middle.legend(loc="upper left")
bottom.semilogx(sizes, hit_rates, "C2", base=2)
bottom.plot(CACHE_SIZE, hit_rate, "C2o")
bottom.set(title="hit rate for other cache sizes", xlabel="cache size (tokens)", ylabel="hit rate",
           ylim=(0, 1))

price = (READ_PRICE * reused + WRITE_PRICE * (total - reused)).sum() / total.sum()
computed_ms, all_ms = (total - reused).mean() * MS_PER_TOKEN, total.mean() * MS_PER_TOKEN
print(f"workload               {WORKLOAD}, cache of {CACHE_SIZE:,} tokens")
print(f"hit rate               {hit_rate:.0%}")
print(f"average prefill time   {computed_ms:.0f} ms, without cache {all_ms:.0f} ms")
print(f"input price            {price:.0%} of the price without cache")
plt.show()
