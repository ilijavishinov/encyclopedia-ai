"""The emergent abilities debate: sudden jump or wrong ruler?

Simulates models from 10 million to 1 trillion parameters, tests them with a
harsh or a mild measure, and forecasts large models from small ones.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
WORLD = "steady"     # steady progress, or a real "jump" at 20 billion parameters
RULER = "exact"      # exact (all tokens right) or partial (share of right tokens)
ANSWER_TOKENS = 10   # K: tokens in the answer (1 to 40)
QUESTIONS = 178      # n: test questions (10 to 1000000)
LARGEST = 1e9        # largest model trained so far (1e8 to 1e12)
SEED = 3

A, GAMMA = 4, 0.5    # loss per token: 4 at 10 million parameters, then a power law


def loss(size):
    """Average surprise at each token of the right answer."""
    steady = A * (size / 1e7) ** -GAMMA
    if WORLD == "steady":
        return steady
    found = 1 / (1 + np.exp(-(np.log10(size) - np.log10(2e10)) / .04))   # 0 before the jump, 1 after it
    guessing = 2.4 - .05 * np.log10(size / 1e7)
    return found * steady + (1 - found) * guessing


def score(loss_per_token):
    p = np.exp(-loss_per_token)                    # chance that one token is right
    return p**ANSWER_TOKENS if RULER == "exact" else p


# --- test every model with a finite number of questions ---------------------
rng = np.random.default_rng(SEED)
models = 10 ** np.linspace(7, 12, 16)
trials = QUESTIONS if RULER == "exact" else QUESTIONS * ANSWER_TOKENS
measured_score = rng.binomial(trials, score(loss(models))) / trials
measured_loss = loss(models) * (1 + rng.normal(size=16) / np.sqrt(QUESTIONS * ANSWER_TOKENS))

# --- forecast: a straight line through the losses of the models trained so far
known = models <= LARGEST * 1.001
slope, height = np.polyfit(np.log(models[known]), np.log(measured_loss[known]), 1)


def forecast_loss(size):
    return np.exp(height + slope * np.log(size))


# --- draw ---------------------------------------------------------------
x = np.logspace(7, 12, 400)
fig, (top, low) = plt.subplots(2, 1, figsize=(8, 7), sharex=True, layout="constrained")
top.plot(x, score(loss(x)), color="C0", alpha=.5, label="true ability")
top.plot(x[x >= LARGEST], score(forecast_loss(x[x >= LARGEST])), "--", color="C1", label="forecast from the losses")
low.plot(x, forecast_loss(x), "--", color="C1", label="straight line through the trained models")
for ax, values in ((top, measured_score), (low, measured_loss)):
    ax.plot(models[known], values[known], "o", color="C0", label="trained models")
    ax.plot(models[~known], values[~known], "o", mfc="none", color="C0", label="models still to come")
    ax.axvspan(LARGEST, 1e12, color="0.5", alpha=.12)
top.set(xscale="log", ylabel="score on the task", ylim=(-.03, 1.03),
        title="all tokens must be right" if RULER == "exact" else "partial credit")
low.set(yscale="log", xlabel="parameters", ylabel="loss per token", title="the same models, measured finely")
top.legend()
low.legend()

print(f"trained models with a score of exactly 0: {(measured_score[known] == 0).sum()} of {known.sum()}")
print(f"best trained model                        {measured_score[known][-1]:.1%}")
for size in (1e10, 1e11):
    print(f"{size / 1e9:3.0f} billion parameters: forecast {score(forecast_loss(size)):.0%}, truth {score(loss(size)):.0%}")
if WORLD == "steady":
    k = ANSWER_TOKENS if RULER == "exact" else 1
    low10, high50 = [1e7 * (A * k / -np.log(s)) ** (1 / GAMMA) for s in (.1, .5)]
    print(f"from 10% to 50%: {low10 / 1e9:.3g} to {high50 / 1e9:.3g} billion parameters, {high50 / low10:.0f} times larger")
plt.show()
