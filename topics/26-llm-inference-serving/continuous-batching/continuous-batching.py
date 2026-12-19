"""Continuous batching & PagedAttention.

Serves the same 60 requests with three schedulers and shows who sits in which
seat, how much of the reserved memory is used, and when the requests finish.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SPREAD = 1.0          # spread of the answer lengths (log-normal), 0 = all equal
PAGE = 16             # tokens per page, a power of two from 8 to 256
SEED = 1
REQUESTS = 60
MEMORY = 8192         # cache memory in tokens
MAX_LENGTH = 1024     # longest allowed prompt + answer
SEATS = 32            # most requests that may run at once when pages are used

rng = np.random.default_rng(SEED)
prompts = rng.integers(40, 200, REQUESTS)
answers = 220 * np.exp(SPREAD * rng.normal(size=REQUESTS) - SPREAD**2 / 2)
answers = np.clip(np.round(answers), 5, MAX_LENGTH - prompts).astype(int)


def simulate(refill, paged):
    """One loop round = one pass through the model = one new token for every running request."""
    unit = PAGE if paged else MAX_LENGTH               # memory is handed out in these units
    free = MEMORY // unit
    seats = [None] * (SEATS if paged else free)        # request number per seat
    written = np.zeros(REQUESTS, int)
    pages = np.zeros(REQUESTS, int)
    queue, bars, finished = list(range(REQUESTS)), [], np.zeros(REQUESTS, int)
    start = np.zeros(REQUESTS, int)
    t = useful = used = held = paused = 0

    def need(r):                                       # units needed to write one more token
        return int(np.ceil((prompts[r] + written[r] + 1) / unit)) if paged else 1

    def leave(seat):
        nonlocal free
        r = seats[seat]
        free += pages[r]
        pages[r] = 0
        bars.append((seat, start[r], t, finished[r] or t))
        seats[seat] = None

    while queue or any(r is not None for r in seats):
        if refill or all(r is None for r in seats):    # static batching waits for an empty bus
            for seat in range(len(seats)):
                if seats[seat] is None and queue and need(queue[0]) <= free:
                    r = queue.pop(0)
                    seats[seat], start[r], pages[r] = r, t, need(r)
                    free -= pages[r]
        for r in sorted(r for r in seats if r is not None):      # the oldest get their page first
            while r in seats and pages[r] < need(r):
                if free:
                    pages[r] += 1
                    free -= 1
                else:                                  # pause the newest request, it continues later
                    newest = max(x for x in seats if x is not None)
                    leave(seats.index(newest))
                    queue.insert(0, newest)
                    paused += 1
        t += 1
        running = [r for r in seats if r is not None]
        for r in running:
            if written[r] < answers[r]:
                written[r] += 1
                useful += 1
                if written[r] == answers[r]:
                    finished[r] = t
        used += sum(prompts[r] + written[r] for r in running)
        held += sum(pages[r] for r in running) * unit
        if refill or all(finished[r] for r in running):
            for seat, r in enumerate(seats):
                if r is not None and finished[r]:
                    leave(seat)
    return dict(passes=t, bars=bars, finished=np.sort(finished), seats=len(seats),
                running=useful / t, memory=used / held, paused=paused)


# --- compute ------------------------------------------------------------
systems = {
    "static batching, space reserved": simulate(refill=False, paged=False),
    "continuous batching, space reserved": simulate(refill=True, paged=False),
    "continuous batching, pages": simulate(refill=True, paged=True),
}

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(4, 1, figsize=(9, 9), sharex=True, layout="constrained")
for ax, (name, s) in zip(axes, systems.items()):
    for k, (seat, begin, end, done) in enumerate(s["bars"]):
        ax.barh(seat, end - begin, left=begin, height=0.85, color="0.75")        # finished, but seat blocked
        ax.barh(seat, done - begin, left=begin, height=0.85, color=f"C{k % 8}")  # writing
    ax.set(title=f"{name}: {s['passes']:,} passes", ylabel="seat", ylim=(s["seats"] - 0.5, -0.5))
    ax.grid(False)
for (name, s), color in zip(systems.items(), ["C7", "C3", "C0"]):
    axes[3].step(np.r_[0, s["finished"]], np.arange(REQUESTS + 1), where="post", color=color, label=name)
axes[3].set(xlabel="passes through the model", ylabel="requests finished", ylim=(0, None))
axes[3].legend(loc="lower right")

print(f"{'':<38}passes  running  memory used  mean finish  paused")
for name, s in systems.items():
    print(f"{name:<38}{s['passes']:>6,}{s['running']:>9.1f}{s['memory']:>13.0%}"
          f"{s['finished'].mean():>13.0f}{s['paused']:>8}")
plt.show()
