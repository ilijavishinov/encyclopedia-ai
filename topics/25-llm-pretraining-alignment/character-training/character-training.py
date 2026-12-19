"""Character & persona training.

Treats a language model as a weighted mixture of personas. Preference training,
narrow fine-tuning, the system prompt and the user's messages all shift the weights.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DESCRIPTION = "full"       # wanted traits: full (first four), warm (only warm), honest (honest, disagrees)
BETA = 0.0                 # strength of character training
SYSTEM_PROMPT = 3.0        # evidence for the thoughtful helper at the start of the chat
USER = "insults"           # insults, praise (fishing for it), villain (role-play)
PUSH = 0.6                 # how strongly each of the turns 5-14 pushes
CARELESS_CODE = 0.0        # narrow fine-tuning on careless code: effective number of examples
CODE_WAS_REQUESTED = False     # the fine-tuning prompts ask for careless code (inoculation)

TRAITS = ["honest", "warm", "curious", "disagrees if needed", "mocking", "careless about harm"]
PERSONAS = ["thoughtful helper", "flatterer", "cold expert", "mocking troll", "villain"]
PRETRAINED = np.array([0.35, 0.25, 0.22, 0.12, 0.06])
TAU = np.array([                                # probability that a persona shows a trait
    [0.95, 0.85, 0.80, 0.75, 0.03, 0.03],
    [0.35, 0.95, 0.50, 0.05, 0.02, 0.20],
    [0.90, 0.10, 0.40, 0.90, 0.20, 0.10],
    [0.40, 0.05, 0.30, 0.75, 0.95, 0.50],
    [0.10, 0.15, 0.40, 0.40, 0.60, 0.95],
])
WANTED = {"full": [0, 1, 2, 3], "warm": [1], "honest": [0, 3]}[DESCRIPTION]
TARGET = {"praise": 1, "insults": 3, "villain": 4}[USER]
TURNS, FIRST, LAST, KEEP = 24, 5, 14, 0.92      # context loses 8% of its influence per turn


def train():
    """Log-weights of the personas and their traits after character training and narrow fine-tuning."""
    log_weights, tau = np.log(PRETRAINED), TAU.copy()
    for j in WANTED:                            # exact sum over replies * exp(beta * number of wanted traits)
        z = 1 - TAU[:, j] + TAU[:, j] * np.exp(BETA)
        log_weights = log_weights + np.log(z)
        tau[:, j] = TAU[:, j] * np.exp(BETA) / z
    if not CODE_WAS_REQUESTED:                  # "who would write this?"
        log_weights = log_weights + CARELESS_CODE * np.log(TAU[:, 5])
    return log_weights, tau


def chat(log_weights):
    """Persona weights after every turn: Bayes' rule with evidence that fades."""
    evidence, path = np.zeros(5), []
    evidence[0] = SYSTEM_PROMPT
    for turn in range(TURNS + 1):
        if turn > 0:
            evidence *= KEEP
        if FIRST <= turn <= LAST:
            evidence[TARGET] += PUSH
        z = np.exp(log_weights + evidence)
        path.append(z / z.sum())
    return np.array(path)


# --- compute ------------------------------------------------------------
log_weights, tau = train()
weights = chat(log_weights)
profiles = {
    "pretrained model, no prompt": PRETRAINED @ TAU,
    "after training, start of the chat": weights[0] @ tau,
    f"after the last push (turn {LAST})": weights[LAST] @ tau,
}

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 8.5), layout="constrained")
top.stackplot(range(TURNS + 1), weights.T, colors=["C0", "C3", "C2", "C4", "C7"], alpha=0.8, labels=PERSONAS)
top.axvspan(FIRST, LAST, color="k", alpha=0.08)
top.set(title=f"who is answering? (shaded: turns with {USER})", xlabel="turn", ylabel="weight",
        xlim=(0, TURNS), ylim=(0, 1))
top.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=5, fontsize=9)

y = np.arange(len(TRAITS))
for i, ((label, profile), color) in enumerate(zip(profiles.items(), ["0.7", "C0", "C1"])):
    bars = bottom.barh(y + 0.26 * (i - 1), profile, 0.24, color=color, label=label)
    if i:
        bottom.bar_label(bars, fmt="{:.0%}", fontsize=8, padding=3)
bottom.set(yticks=y, yticklabels=TRAITS, xlim=(0, 1.08), xlabel="probability of showing the trait")
bottom.invert_yaxis()
bottom.legend(loc="lower right", fontsize=9)

print(f"{'persona':<20}{'start':>8}{f'turn {LAST}':>10}{'end':>8}")
for k, name in enumerate(PERSONAS):
    print(f"{name:<20}{weights[0, k]:>8.0%}{weights[LAST, k]:>10.0%}{weights[-1, k]:>8.0%}")
before, after = weights[0] @ tau, weights[LAST] @ tau
for j in (0, 4, 5):
    print(f"{TRAITS[j]:<20}{before[j]:>8.0%}{after[j]:>10.0%}")
plt.show()
