"""In-context learning as implicit gradient descent.

A prompt holds k examples (x, y) of a hidden linear function. Compares what attention
layers can compute from the prompt alone with the best possible answer, least squares.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DIMENSION = 5      # d: length of each input x
EXAMPLES = 10      # examples in the prompt for the lower panel
STEP_SIZE = 1.0    # relative to the stability limit: above 2 it diverges
LAYERS = 8         # linear-attention layers = gradient descent steps
NOISE = 0.1        # noise in the labels y
BETA = 2.0         # sharpness of softmax attention
PROMPTS = 60       # random prompts averaged in the upper panel
K_MAX = 40
SEED = 35

NAMES = ["1 linear-attention layer = 1 GD step", f"{LAYERS} layers = {LAYERS} GD steps",
         "least squares (optimal)", "softmax attention (kernel smoother)"]
COLORS = ["C3", "C2", "C0", "C1"]
rng = np.random.default_rng(SEED)


def make_prompt(k):
    w = rng.normal(size=DIMENSION)                       # the hidden rule
    X = rng.normal(size=(k, DIMENSION))
    return w, X, X @ w + NOISE * rng.normal(size=k)


def learning_rate(k):
    """STEP_SIZE divided by an estimate of the largest eigenvalue of X^T X."""
    return STEP_SIZE / (k * (1 + np.sqrt(DIMENSION / k)) ** 2)


def linear_attention(X, y, query):
    """One layer: keys x_i, values y_i, no softmax. The scores are plain dot products."""
    return learning_rate(len(X)) * (X @ query) @ y


def gradient_descent(X, y, steps):
    """Least squares by gradient descent from w = 0. One layer of linear attention per step."""
    w = np.zeros(DIMENSION)
    for _ in range(steps):
        w = w - learning_rate(len(X)) * X.T @ (X @ w - y)
    return w


def least_squares(X, y):
    return np.linalg.solve(X.T @ X + 1e-3 * np.eye(DIMENSION), X.T @ y)


def softmax_attention(X, y, query):
    """A weighted average of the example answers: examples that look like the query count more."""
    scores = BETA * X @ query / np.sqrt(DIMENSION)
    weights = np.exp(scores - scores.max())
    return weights @ y / weights.sum()


# --- compute ------------------------------------------------------------
errors = np.zeros((PROMPTS, K_MAX, 4))
for p in range(PROMPTS):
    w, X, y = make_prompt(K_MAX)
    query = rng.normal(size=DIMENSION)
    for k in range(1, K_MAX + 1):                        # the same prompt, cut after k examples
        Xk, yk = X[:k], y[:k]
        answers = [linear_attention(Xk, yk, query), gradient_descent(Xk, yk, LAYERS) @ query,
                   least_squares(Xk, yk) @ query, softmax_attention(Xk, yk, query)]
        errors[p, k - 1] = np.minimum((np.array(answers) - w @ query) ** 2, 25)   # cap rare explosions
curves = errors.mean(0) / DIMENSION                      # 1 = always answering 0

w, X, y = make_prompt(EXAMPLES)
query = rng.normal(size=DIMENSION)
implicit = [gradient_descent(X, y, 1), gradient_descent(X, y, LAYERS), least_squares(X, y)]
same = abs(linear_attention(X, y, query) - implicit[0] @ query)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7.5), height_ratios=[1.4, 1], layout="constrained")
for name, color, curve in zip(NAMES, COLORS, curves.T):
    top.plot(np.arange(1, K_MAX + 1), curve, color=color, label=name)
top.axvline(DIMENSION, color="0.6", ls="--", label="k = d")
top.axvline(EXAMPLES, color="k", lw=1)
top.set(title=f"error of the answer to a new query (mean of {PROMPTS} prompts, d = {DIMENSION})",
        xlabel="examples in the prompt k", ylabel="squared error / d", xlim=(1, K_MAX), ylim=(0, 1.4))
top.legend(loc="upper right")

index = np.arange(DIMENSION)
for j, (weights, color, name) in enumerate(zip([w, *implicit], ["0.5", *COLORS], ["true weights", *NAMES])):
    bottom.bar(index - 0.3 + 0.2 * j, weights, 0.18, color=color, label=name)
bottom.axhline(0, color="k", lw=0.8)
bottom.set(title=f"one prompt with k = {EXAMPLES}: the weights each method uses without any training",
           xlabel="weight", xticks=index)
bottom.margins(y=0.25)
bottom.legend(ncols=2, loc="upper center", fontsize=7.5)

print(f"squared error / d       k = {DIMENSION:<6} k = {EXAMPLES:<5} k = {K_MAX}")
for name, curve in zip(["1 GD step", f"{LAYERS} GD steps", "least squares", "softmax attention"], curves.T):
    print(f"{name:<20}{curve[DIMENSION - 1]:>9.3f}{curve[EXAMPLES - 1]:>11.3f}{curve[-1]:>10.3f}")
print(f"linear attention and one GD step give the same answer: difference {same:.0e}")
plt.show()
