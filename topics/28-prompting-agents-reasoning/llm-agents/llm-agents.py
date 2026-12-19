"""LLM agents and tool use (ReAct).

Runs a toy thought-action-observation loop with two real tools, then shows how
per-step errors compound over long tasks and how much detection and retries help.
"""
import re

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
P = 0.95           # reliability of one step
STEPS = 20         # task length n
DETECT = 0.7       # chance that a failed step is noticed (a test fails, a tool returns an error)
RETRIES = 2        # retries allowed per noticed failure
RUNS = 500         # simulated tasks per dot
TRACE_P = 0.5      # step reliability in the printed trace, low so that you see some failures
SEED = 8
rng = np.random.default_rng(SEED)

# --- 1. the agent loop --------------------------------------------------
FACTS = {
    "tallest mountain in the Ardel range": "Mount Kesh, 4,812 m",
    "deepest lake near Mount Kesh": "Lake Varn: surface at 2,100 m, 312 m deep",
}


def search(query):
    return FACTS.get(query, "no results")


def calc(expression):
    if not re.fullmatch(r"[\d+\-*/(). ]+", expression):   # only arithmetic may reach eval
        return "error"
    return str(eval(expression))


TOOLS = {"search": search, "calc": calc}
# What the "LLM" says at each step. A real agent would generate this from the trace so far.
PLAN = [
    ("I need the tallest mountain in the Ardel range first.", "search",
     "tallest mountain in the Ardel range"),
    ("Now find the deepest lake near Mount Kesh.", "search", "deepest lake near Mount Kesh"),
    ("Summit 4,812 m; lake bottom = 2,100 - 312 m.", "calc", "4812 - (2100 - 312)"),
    ("I have everything I need.", "answer", "About 3,024 m from the summit to the bottom of Lake Varn."),
]


def run_agent():
    """Thought -> action -> observation, until an answer. Some searches get a typo (a failed step)."""
    trace = []
    for thought, tool, argument in PLAN:
        trace.append(f"Thought: {thought}")
        if tool == "answer":
            return trace + [f"Answer:  {argument}"]
        for attempt in range(RETRIES + 1):
            typo = tool == "search" and rng.random() >= TRACE_P
            sent = argument.replace("e", "", 1) if typo else argument
            observation = TOOLS[tool](sent)
            trace += [f'Action:  {tool}("{sent}")', f"Observation: {observation}"]
            if observation != "no results":
                break
            if attempt == 0 and rng.random() >= DETECT:     # the failure is not noticed
                return trace + ["Thought: I'll guess instead. (the error propagates)"]
        else:
            return trace + ["Gave up: no retries left."]


# --- 2. compounding errors ----------------------------------------------
def simulate(n):
    """Share of tasks in which all n steps work, without and with detection + retries."""
    failed = rng.random((RUNS, n)) >= P
    noticed = rng.random((RUNS, n)) < DETECT
    retry_works = (rng.random((RUNS, n, RETRIES)) < P).any(axis=2)
    still_failed = failed & ~(noticed & retry_works)
    return (~failed.any(axis=1)).mean(), (~still_failed.any(axis=1)).mean()


def horizon(p):
    """Task length at which success has dropped to one half."""
    return np.log(0.5) / np.log(p) if p < 1 else np.inf


p_eff = P + (1 - P) * DETECT * (1 - (1 - P) ** RETRIES)
n = np.arange(1, 101)
checkpoints = np.unique([5, 10, STEPS, 40, 60, 80, 100])
simulated = np.array([simulate(k) for k in checkpoints])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
for p, color, dots, label in [(P, "C1", simulated[:, 0], f"no recovery: {P:.3g}ⁿ"),
                              (p_eff, "C0", simulated[:, 1], f"detection + retries: {p_eff:.4f}ⁿ")]:
    ax.plot(n, p**n, color=color, label=label)
    ax.plot(checkpoints, dots, "o", color=color, mec="k", ms=6, label=f"simulated, {RUNS} runs each")
    if horizon(p) <= 100:
        ax.plot(horizon(p), 0.5, "D", color="k", ms=5)
        ax.annotate(f"{horizon(p):.0f} steps", (horizon(p), 0.5), xytext=(6, 6), textcoords="offset points")
ax.axhline(0.5, color="0.6", ls="--", lw=1)
ax.axvline(STEPS, color="k", lw=1)
ax.set(title="Small per-step errors compound over long tasks", xlabel="task length n (steps)",
       ylabel="chance that the task succeeds", xlim=(0, 101), ylim=(0, 1.03))
ax.legend()

print(f"one agent run with step reliability {TRACE_P}:")
print("\n".join(run_agent()) + "\n")
at_n = list(checkpoints).index(STEPS)
print(f"success at n = {STEPS}       formula   {RUNS} runs")
print(f"  no recovery          {P**STEPS:6.1%}    {simulated[at_n, 0]:6.1%}")
print(f"  with recovery        {p_eff**STEPS:6.1%}    {simulated[at_n, 1]:6.1%}")
print(f"effective per-step p   {p_eff:.2%}")
print(f"50% horizon (steps)    {horizon(P):.0f} raw, {horizon(p_eff):.0f} recovered")
plt.show()
