"""Speech-native LLMs: when may the assistant start to talk?

Simulates spoken turns with thinking pauses and compares a chain (silence detector, then
three models) with a native model that also listens to how the voice sounds.
"""
from math import erfc, log, sqrt

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SILENCE = 0.5       # chain: seconds of silence it waits for
PROCESSING = 0.8    # chain: seconds for recognize + think + speak
CLEARNESS = 2.5     # native: how clearly the voice shows the end (0 = not at all)
CERTAINTY = 0.9     # native: how sure it must be before it answers
SEED = 12

TURNS = 20000
PAUSES = 1.2                # thinking pauses per turn, on average
TYPICAL, SPREAD = 0.4, 0.7  # pause length: log-normal with this median (seconds)
STEP = 0.08                 # one step of the model, seconds

rng = np.random.default_rng(SEED)
pauses_per_turn = rng.poisson(PAUSES, TURNS)
turn_of_pause = np.repeat(np.arange(TURNS), pauses_per_turn)
pause = TYPICAL * np.exp(SPREAD * rng.standard_normal(len(turn_of_pause)))
cue_pause, cue_end = rng.standard_normal(len(pause)), rng.standard_normal(TURNS)
silence = STEP * np.arange(1, 61)
still_pausing = np.array([erfc(log(s / TYPICAL) / SPREAD / sqrt(2)) / 2 for s in silence])  # P(pause longer than s)


def interrupted(answer_after):
    """Share of turns in which the answer starts during a thinking pause."""
    hit = np.bincount(turn_of_pause, weights=pause > answer_after, minlength=TURNS)
    return (hit > 0).mean()


def native_wait(cue, clearness, certainty):
    """Silence needed until the probability that the speaker is done exceeds the certainty."""
    prior_odds = 1 / PAUSES                                       # one real end for every 1.2 pauses
    odds = prior_odds * np.exp(clearness * cue)[:, None] / still_pausing
    enough = odds >= certainty / (1 - certainty)
    return np.where(enough.any(1), silence[enough.argmax(1)], silence[-1])


def native(clearness, certainty):
    wait_end = native_wait(cue_end + clearness / 2, clearness, certainty) + 2 * STEP
    wait_pause = native_wait(cue_pause - clearness / 2, clearness, certainty) + 2 * STEP
    return np.median(wait_end), np.quantile(wait_end, 0.9), interrupted(wait_pause)


# --- compute --------------------------------------------------------------
delays = np.linspace(0.1, 2.5, 60)
chain_curve = np.array([interrupted(d) for d in delays])
certainties = [0.5, 0.6, 0.7, 0.8, 0.87, 0.92, 0.95, 0.97, 0.985, 0.993, 0.997, 0.999]
native_curve = np.array([native(CLEARNESS, c) for c in certainties])
chain_wait, chain_cut = SILENCE + PROCESSING, interrupted(SILENCE + PROCESSING)
typical, slow, native_cut = native(CLEARNESS, CERTAINTY)

# --- draw -------------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
reachable = delays >= PROCESSING + 0.1
left.plot(delays, chain_curve, ":", color="C1", label="chain, out of reach (computing)")
left.plot(delays[reachable], chain_curve[reachable], color="C1", lw=2.5, label="chain, all silence settings")
left.plot(native_curve[:, 0], native_curve[:, 2], color="C0", lw=2.5, label="native, all degrees of caution")
left.plot(chain_wait, chain_cut, "o", color="C1", ms=10)
left.plot(typical, native_cut, "o", color="C0", ms=10)
left.axvline(0.2, color="C2", ls="--", label="people: 0.2 s")
left.set(title="fast or polite?", xlabel="typical wait for the answer (s)", ylabel="turns interrupted", ylim=(0, 0.8))
left.yaxis.set_major_formatter("{x:.0%}")
left.legend()
cues = np.linspace(-4, 4, 200)
right.plot(cues, native_wait(cues, CLEARNESS, CERTAINTY) + 2 * STEP, color="C0", lw=2.5, label="native: wait")
right.axhline(chain_wait, color="C1", lw=2.5, label="chain: always the same")
right.axvspan(-CLEARNESS / 2 - 1, -CLEARNESS / 2 + 1, color="0.5", alpha=0.15, label="typical for a pause")
right.axvspan(CLEARNESS / 2 - 1, CLEARNESS / 2 + 1, color="C2", alpha=0.15, label="typical for the end")
right.set(title="what the voice changes", xlabel='cue in the voice (right: "I am done")', ylabel="wait (s)", ylim=(0, None))
right.legend()

print(f"chain    wait {chain_wait:.2f} s, interrupts {chain_cut:.1%} of the turns")
print(f"native   typical wait {typical:.2f} s, slowest 10% over {slow:.2f} s, interrupts {native_cut:.1%}")
plt.show()
