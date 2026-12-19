"""Temporal knowledge graphs.

Joins real facts by their periods (who was in office together?) and forecasts a
simulated stream of events with a memory that fades.
"""
import itertools

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATE = 2019.0                        # snapshot date (decimal year)
JOIN = ["Germany", "France"]         # any of Germany, France, UK
HABIT_LENGTH = 40                    # a habit lasts about this many steps
REGULARITY = 0.6                     # how often the habit is followed
HALF_LIFE = 8
SEED = 2

FIRST, LAST = 1980, 2026             # the facts are cut off at the end of 2025
# name and start of office as (year, month, day); the next start is the end
OFFICE = {
    "Germany": [("Schmidt", 1974, 5, 16), ("Kohl", 1982, 10, 1), ("Schröder", 1998, 10, 27),
                ("Merkel", 2005, 11, 22),
                ("Scholz", 2021, 12, 8), ("Merz", 2025, 5, 6)],
    "France": [("Giscard", 1974, 5, 27), ("Mitterrand", 1981, 5, 21), ("Chirac", 1995, 5, 17),
               ("Sarkozy", 2007, 5, 16),
               ("Hollande", 2012, 5, 15), ("Macron", 2017, 5, 14)],
    "UK": [("Thatcher", 1979, 5, 4), ("Major", 1990, 11, 28), ("Blair", 1997, 5, 2), ("Brown", 2007, 6, 27),
           ("Cameron", 2010, 5, 11), ("May", 2016, 7, 13), ("Johnson", 2019, 7, 24), ("Truss", 2022, 9, 6),
           ("Sunak", 2022, 10, 25), ("Starmer", 2024, 7, 5)],
}


# --- part 1: facts with periods --------------------------------------------
def periods(country):
    """(name, begin, end) with the begin included and the end excluded."""
    begin = [y + (m - 1) / 12 + (d - 1) / 365 for _, y, m, d in OFFICE[country]]
    return [(row[0], b, e) for row, b, e in zip(OFFICE[country], begin, begin[1:] + [LAST])]


def snapshot(date):
    return {c: next((n for n, b, e in periods(c) if b <= date < e), None) for c in OFFICE}


def temporal_join(countries):
    """All combinations of facts, each with the period they share: latest begin to earliest end."""
    out = []
    for combo in itertools.product(*(periods(c) for c in countries)):
        begin, end = max(FIRST, *(b for _, b, _ in combo)), min(e for _, _, e in combo)
        out.append((" & ".join(n for n, _, _ in combo), begin, end))
    return out


# --- part 2: forecasting -----------------------------------------------------
PAIRS, STEPS, WARM_UP, ANSWERS = 60, 240, 60, 8
popularity = 1 / np.arange(2, ANSWERS + 2)
popularity /= popularity.sum()


def simulate(rng):
    """Each pair follows its current habit most of the time; habits change at random moments."""
    habit = rng.choice(ANSWERS, PAIRS, p=popularity)
    events, habits = np.zeros((PAIRS, STEPS), int), np.zeros((PAIRS, STEPS), int)
    for t in range(STEPS):
        change = rng.random(PAIRS) < 1 / HABIT_LENGTH
        habit = np.where(change, rng.choice(ANSWERS, PAIRS, p=popularity), habit)
        follow = rng.random(PAIRS) < REGULARITY
        habits[:, t], events[:, t] = habit, np.where(follow, habit, rng.choice(ANSWERS, PAIRS, p=popularity))
    return events, habits


def share_right(events, half_life):
    """Predict the answer with the highest faded count, then look at what really happened."""
    fade = 2 ** (-1 / half_life)
    count, right = np.zeros((PAIRS, ANSWERS)), []
    for t in range(STEPS):
        if t >= WARM_UP:
            right.append(count.argmax(1) == events[:, t])
        count *= fade
        count[np.arange(PAIRS), events[:, t]] += 1
    return np.mean(right)


# --- compute ------------------------------------------------------------
pairs = temporal_join(JOIN)
together = [p for p in pairs if p[1] < p[2]]
events, habits = simulate(np.random.default_rng(SEED))
grid = np.array([0.5, 1, 2, 3, 5, 8, 12, 20, 32, 50, 80, 130])
curve = [share_right(events, h) for h in grid]
never_forget = share_right(events, np.inf)
repeat_last = np.mean(events[:, WARM_UP:] == events[:, WARM_UP - 1:-1])
limit = REGULARITY + (1 - REGULARITY) * popularity[habits[:, WARM_UP:]].mean()

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(9, 8.5), height_ratios=[1.1, 0.9, 1.3], layout="constrained")
for row, country in enumerate(OFFICE):
    for name, b, e in periods(country):
        b, inside = max(b, FIRST), b <= DATE < e
        ax[0].barh(row, e - b, left=b, height=0.8, color=f"C{row}", alpha=0.8 if inside else 0.25,
                   edgecolor="white")
        if e - b > 0.35 * len(name):
            ax[0].text((b + e) / 2, row, name, ha="center", va="center", fontsize=8)
for _, b, e in together:
    ax[0].axvline(b, color="0.5", lw=0.6, ls=":")
ax[0].axvline(DATE, color="C7", lw=2)
ax[0].set(title="who led the country", yticks=range(3), yticklabels=OFFICE, xlim=(FIRST, LAST))
ax[0].invert_yaxis()
ax[0].grid(False)

colors = np.array([plt.matplotlib.colors.to_rgb(f"C{i}") for i in range(ANSWERS)])
strip = colors[events[:10, 60:180]]
off_habit = events[:10, 60:180] != habits[:10, 60:180]
strip[off_habit] = 0.35 * strip[off_habit] + 0.65          # pale: the habit was not followed
ax[1].imshow(strip, aspect="auto", interpolation="nearest")
ax[1].set(title="simulated events of ten pairs (colour = answer, pale = noise)", xlabel="time", yticks=[])
ax[1].grid(False)

ax[2].semilogx(grid, curve, "o-", color="C0", label="fading memory")
ax[2].plot(HALF_LIFE, share_right(events, HALF_LIFE), "ko", ms=9, mfc="none", label=f"half-life {HALF_LIFE}")
ax[2].axhline(never_forget, color="C1", label="never forget")
ax[2].axhline(repeat_last, color="C3", label="repeat the last answer")
ax[2].axhline(limit, color="0.4", ls="--", label="if the habit were known")
ax[2].set(title="forecasting the next answer", xlabel="half-life of the memory (steps)", ylabel="share right",
          ylim=(None, limit + 0.12))
ax[2].legend(fontsize=8, ncols=3, loc="upper center")

print(f"snapshot {DATE:.1f}         {snapshot(DATE)}")
print(f"{' + '.join(JOIN):<24}{len(pairs)} combinations, {len(together)} really together "
      f"({1 - len(together) / len(pairs):.0%} wrong if time is ignored)")
for name, b, e in together[:4]:
    print(f"    {name}: {int(b)}-{int(e)}")
print(f"forecast                best half-life {grid[np.argmax(curve)]:g}: {max(curve):.1%}, "
      f"never forget {never_forget:.1%}, "
      f"repeat last {repeat_last:.1%}, limit {limit:.1%}")
plt.show()
