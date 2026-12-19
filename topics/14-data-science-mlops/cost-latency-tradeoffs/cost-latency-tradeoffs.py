"""Cost & latency trade-offs: batches, spare servers and the slow 1%.

Requests arrive at random moments. A free server takes everything that waits, up to the largest batch.
All combinations of batch size and number of servers are simulated; the cheapest one that keeps the
promise "99% within 100 ms" wins.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
REQUESTS_PER_SECOND = 300
BATCH = 1               # largest batch: 1, 2, 4, 8, 16, 32
SERVERS = 8
HICCUPS = 0.0           # share of the batches that take 100 ms longer, for example 0.005
PAGE_NEEDS = 1          # answers needed at the same time for one page
PROMISE = 100           # ms, for 99% of the pages
SEED = 1

FIXED, PER_REQUEST = 20, 1.5        # computing time of a batch of b: 20 + 1.5 b  (ms)
PRICE = 2                           # euros per server and hour (invented)
N = 6000
rng = np.random.default_rng(SEED)
arrival = np.cumsum(rng.exponential(1000 / REQUESTS_PER_SECOND, N))
phase = rng.random()


def simulate(batch, servers):
    """Start and end of every request. One queue; the server that is free first takes the next batch."""
    free = np.zeros(servers)
    start, end = np.zeros(N), np.zeros(N)
    i, hiccup = 0, phase
    while i < N:
        s = free.argmin()
        t = max(free[s], arrival[i])
        k = min(batch, np.searchsorted(arrival, t, side="right") - i)       # everything that waits now
        hiccup += HICCUPS
        slow, hiccup = (100, hiccup - 1) if hiccup >= 1 else (0, hiccup)
        start[i:i + k], end[i:i + k] = t, t + FIXED + PER_REQUEST * k + slow
        free[s] = end[i]
        i += k
    return start, end


def slow_page(latency):
    """The latency that 99% of the pages beat; a page waits for the slowest of its answers."""
    return np.quantile(latency, 0.99 ** (1 / PAGE_NEEDS))


def load(batch, servers):
    return REQUESTS_PER_SECOND * (FIXED + PER_REQUEST * batch + 100 * HICCUPS) / (1000 * batch * servers)


def cost(servers):
    """Euros per million requests: you pay for servers, not for answers."""
    return servers * PRICE / (REQUESTS_PER_SECOND * 3600) * 1e6


# --- compute ------------------------------------------------------------
start, end = simulate(BATCH, SERVERS)
latency = end - arrival
mine = slow_page(latency)
table = {(b, c): slow_page(simulate(b, c)[1] - arrival)
         for b in (1, 2, 4, 8, 16, 32) for c in range(1, 13) if load(b, c) < 1}
good = [(cost(c), p, b, c) for (b, c), p in table.items() if p <= PROMISE]

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplot_mosaic("aa;bc", figsize=(10, 7), layout="constrained")
ax = axes["a"]
show = np.arange(2000, 2045)
zero, rows = arrival[show[0]], np.arange(len(show))
ax.barh(rows, start[show] - arrival[show], left=arrival[show] - zero, color="C3", label="waiting")
ax.barh(rows, end[show] - start[show], left=start[show] - zero, color="C0", label="being computed")
ax.invert_yaxis()
ax.set(xlabel="time, ms", ylabel="request", title=f"{SERVERS} servers, largest batch {BATCH}")
ax.set_xlim(0, min(1500, (end[show] - zero).max() * 1.03))
ax.legend(loc="upper right")

ax = axes["b"]
ax.hist(latency, 60, color="C0", alpha=0.7)
ax.axvline(np.median(latency), color="0.4", label="middle")
ax.axvline(mine, color="C7", label=f"99% of the pages ({PAGE_NEEDS} answers)")
ax.axvline(PROMISE, color="k", ls="--", label="promise")
ax.set(xlabel="latency, ms", ylabel="requests")
ax.legend()

ax = axes["c"]
for j, b in enumerate((1, 2, 4, 8, 16, 32)):
    points = [(cost(c), p) for (size, c), p in table.items() if size == b]
    if points:
        ax.plot(*zip(*points), "o-", ms=3, color=plt.cm.Blues(0.3 + 0.14 * j), label=f"batch {b}")
ax.axhline(PROMISE, color="k", ls="--")
ax.plot(cost(SERVERS), mine, "o", color="C7", ms=9, label="yours")
if good:
    ax.plot(*min(good)[:2], "o", color="C2", ms=11, alpha=0.8, label="cheapest that is good")
ax.set(yscale="log", xlabel="euros per million requests", ylabel="99% latency, ms")
ax.legend(ncols=2, fontsize=8)

overloaded = " (overloaded!)" if load(BATCH, SERVERS) >= 1 else ""
print(f"load with full batches {load(BATCH, SERVERS):.0%}{overloaded}")
print(f"middle latency {np.median(latency):.0f} ms, average {latency.mean():.0f} ms, "
      f"99% of the pages {mine:.0f} ms")
print(f"cost {cost(SERVERS):.2f} euros per million, promise {'kept' if mine <= PROMISE else 'broken'}")
if good:
    price, p, b, c = min(good)
    print(f"cheapest setting that keeps the promise: {c} server(s), batch {b}: {price:.2f} euros, {p:.0f} ms")
else:
    print("no setting keeps the promise")
print(f"if one answer is slow with probability 1%: {1 - 0.99**PAGE_NEEDS:.1%} of the pages are slow")
plt.show()
