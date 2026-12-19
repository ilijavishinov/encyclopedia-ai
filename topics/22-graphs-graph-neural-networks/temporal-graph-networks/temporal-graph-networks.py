"""Temporal graph networks: a memory for every node, and neighbours for the quiet ones.

Simulates a chat whose topics change, and guesses the topic of every message
before it is sent: from the sender's own fading memory, and with the help of
the latest partners' memories.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FORGET = 2.0        # forgetting time in hours (np.inf = never forget)
PARTNERS = 3        # latest partners asked, 0 to 6
TOPIC_LASTS = 12.0  # hours, on average
BATCH = 1           # messages per batch: the memory is only updated after each batch
SEED = 1

TOPICS, TEAMS, TEAM_SIZE, MESSAGES, BURN_IN, STREAMS = 4, 4, 6, 3000, 300, 3
PEOPLE = TEAMS * TEAM_SIZE
TEAM = np.arange(PEOPLE) // TEAM_SIZE
QUIET = np.arange(PEOPLE) % TEAM_SIZE >= 2           # two talkative and four quiet people per team


def make_stream(rng):
    """Messages (time, sender, receiver, topic) and the topic changes of every team."""
    activity = np.where(QUIET, 0.06, 1.0)
    topic, change = rng.integers(0, TOPICS, TEAMS), rng.exponential(TOPIC_LASTS, TEAMS)
    changes = [[(0.0, z)] for z in topic]
    t, stream = 0.0, []
    for _ in range(MESSAGES):
        t += rng.exponential(0.1)                    # ten messages per hour
        for g in range(TEAMS):
            while change[g] < t:
                topic[g] = (topic[g] + rng.integers(1, TOPICS)) % TOPICS
                changes[g].append((change[g], topic[g]))
                change[g] += rng.exponential(TOPIC_LASTS)
        sender = rng.choice(PEOPLE, p=activity / activity.sum())
        same_team = (TEAM == TEAM[sender]) == (rng.uniform() < 0.9)     # 90% stay in the team
        p = activity * same_team * (np.arange(PEOPLE) != sender)
        receiver = rng.choice(PEOPLE, p=p / p.sum())
        z = topic[TEAM[sender]] if rng.uniform() < 0.85 else rng.integers(0, TOPICS)
        stream.append((t, sender, receiver, z))
    return stream, changes


def replay(stream, forget, partners):
    """Predict each topic first, update the memories afterwards. Returns hits and the senders."""
    memory, updated = np.zeros((PEOPLE, TOPICS)), np.zeros(PEOPLE)
    latest = [[] for _ in range(PEOPLE)]             # partners, most recent one last
    hits, senders, waiting = [], [], []
    for i, (t, sender, receiver, z) in enumerate(stream):
        guess = memory[sender] * np.exp(-(t - updated[sender]) / forget)
        friends = latest[sender][-partners:] if partners else []
        if friends:
            faded = memory[friends] * np.exp(-(t - updated[friends]) / forget)[:, None]
            guess = guess + faded.mean(0)
        if i >= BURN_IN:
            hits.append(guess.max() > 0 and guess.argmax() == z)
            senders.append(sender)
        waiting.append((t, sender, receiver, z))
        if len(waiting) == BATCH:
            for time, a, b, topic in waiting:
                for me, other in ((a, b), (b, a)):
                    memory[me] *= np.exp(-(time - updated[me]) / forget)
                    memory[me, topic] += 1
                    updated[me] = time
                    if other in latest[me]:
                        latest[me].remove(other)
                    latest[me].append(other)
            waiting = []
    return np.array(hits), np.array(senders)


def accuracy(streams, forget, partners):
    """Share of guessed topics for the quiet people and for everybody."""
    results = [replay(stream, forget, partners) for stream, _ in streams]
    return np.mean([(hits[QUIET[who]].mean(), hits.mean()) for hits, who in results], 0)


streams = [make_stream(np.random.default_rng([SEED, s])) for s in range(STREAMS)]
times = 10 ** np.arange(-0.5, 2.6, 0.5)
own = np.array([accuracy(streams, f, 0) for f in times])
helped = np.array([accuracy(streams, f, PARTNERS) for f in times])
static = accuracy(streams, np.inf, max(PARTNERS, 1))
now = {"own memory": accuracy(streams, FORGET, 0), f"with {PARTNERS} partners": accuracy(streams, FORGET, PARTNERS)}

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7.5), height_ratios=[1.3, 1], layout="constrained")
stream, changes = streams[0]
colors = ["C0", "C1", "C2", "C6"]
start, end = 100, 148
for g, steps in enumerate(changes):
    for (a, z), (b, _) in zip(steps, steps[1:] + [(1e9, 0)]):
        if b > start and a < end:
            top.fill_between([max(a, start), min(b, end)], g * TEAM_SIZE - 0.5, (g + 1) * TEAM_SIZE - 0.5,
                             color=colors[z], alpha=0.17, lw=0)
part = [m for m in stream if start < m[0] < end]
for t, u, v, z in part:
    top.plot([t, t], [u, v], color=colors[z], lw=0.6, alpha=0.35)
for people in (1, 2):
    top.scatter([m[0] for m in part], [m[people] for m in part], s=11, c=[colors[m[3]] for m in part], zorder=3)
top.set(title="every message is a pair of dots, background: the topic of the team", xlabel="hours",
        xlim=(start, end), ylim=(PEOPLE - 0.5, -0.5))
top.set_yticks(range(PEOPLE), [f"{'ABCD'[g]}{i % TEAM_SIZE + 1}" for i, g in enumerate(TEAM)], fontsize=7)
top.grid(False)
bottom.plot(times, own[:, 0], "o-", color="C1", label="own memory only")
bottom.plot(times, helped[:, 0], "o-", color="C0", label=f"memory + {PARTNERS} latest partners")
bottom.axhline(static[0], color="k", ls="--", label="static graph (never forgets)")
bottom.axvline(min(FORGET, times[-1]), color="0.6", lw=1)
bottom.set(title="topics of quiet people guessed correctly", xlabel="forgetting time in hours", ylabel="accuracy",
           xscale="log", ylim=(0.2, 1))
bottom.legend()

print(f"forgetting time {FORGET:g} h, topics last {TOPIC_LASTS:g} h, batches of {BATCH}")
for name, (quiet, everybody) in now.items():
    print(f"{name:<18} quiet people {quiet:.1%}, everybody {everybody:.1%}")
print(f"{'static graph':<18} quiet people {static[0]:.1%}, everybody {static[1]:.1%}")
print(f"best forgetting time with partners: {times[helped[:, 0].argmax()]:.1f} h")
plt.show()
