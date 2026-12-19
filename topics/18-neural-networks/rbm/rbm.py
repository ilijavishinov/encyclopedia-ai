"""Restricted Boltzmann machines: learning a distribution with contrastive divergence.

Trains an RBM on the 30 "bars and stripes" images (4 x 4 pixels). It is small enough
to sum the partition function exactly, so the true log-likelihood can be followed.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
HIDDEN = 8             # hidden units (1 to 12)
GIBBS_STEPS = 1        # k in CD-k (1 to 10)
LEARNING_RATE = 0.3
EPOCHS = 3000          # full-batch updates
N_CHAINS = 12          # Gibbs chains that sample from the model while it trains
SEED = 0

rng = np.random.default_rng(SEED)
bits = (np.arange(16)[:, None] >> np.arange(4)) & 1                  # all 16 patterns of 4 on/off values
rows, columns = np.repeat(bits, 4, axis=1), np.tile(bits, (1, 4))
DATA = np.unique(np.vstack([rows, columns]), axis=0).astype(float)   # 30 images: full rows or full columns


def sigmoid(a):
    return 1 / (1 + np.exp(-a))


def softplus(a):
    return np.logaddexp(0, a)


def sample(p):
    return (rng.random(p.shape) < p).astype(float)


def hidden_given(v):
    return sigmoid(c + v @ W)                    # no connections within a layer: all units at once


def visible_given(h):
    return sigmoid(b + h @ W.T)


def contrastive_divergence():
    """Gradient estimate: correlations under the data minus correlations after k Gibbs steps."""
    h_data = hidden_given(DATA)
    v, h = DATA, h_data
    for _ in range(GIBBS_STEPS):
        v = sample(visible_given(sample(h)))
        h = hidden_given(v)
    n = len(DATA)
    return (DATA.T @ h_data - v.T @ h) / n, (DATA - v).mean(0), (h_data - h).mean(0)


def exact_log_probabilities():
    """log p(v) of the 30 images. log Z sums over all 2^HIDDEN hidden states, the pixels in closed form."""
    log_terms = all_hidden @ c + softplus(b + all_hidden @ W.T).sum(1)
    log_z = log_terms.max() + np.log(np.exp(log_terms - log_terms.max()).sum())
    return DATA @ b + softplus(c + DATA @ W).sum(1) - log_z


# --- train --------------------------------------------------------------
W = rng.normal(0, 0.1, (16, HIDDEN))             # weights: pixels x hidden units
b, c = np.zeros(16), np.zeros(HIDDEN)            # biases of the pixels and of the hidden units
all_hidden = ((np.arange(2**HIDDEN)[:, None] >> np.arange(HIDDEN)) & 1).astype(float)
chains = sample(np.full((N_CHAINS, 16), 0.5))

history = [(0, exact_log_probabilities())]
for epoch in range(1, EPOCHS + 1):
    for p, g in zip((W, b, c), contrastive_divergence()):
        p += LEARNING_RATE * g
    if epoch % 10 == 0:
        history.append((epoch, exact_log_probabilities()))
        chains = sample(visible_given(sample(hidden_given(chains))))
epochs = [e for e, _ in history]
likelihood = np.array([logp.mean() for _, logp in history])
valid = np.array([np.exp(logp).sum() for _, logp in history])     # total probability of the 30 images
shown_valid = [(image == DATA).all(1).any() for image in chains]

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 8), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.25])
axes = top.subplots(3, 12)
limit = abs(W).max()
for k, (data_ax, weight_ax, chain_ax) in enumerate(axes.T):
    data_ax.imshow(DATA[k * 7 % 30].reshape(4, 4), cmap="Greys", vmin=0, vmax=1)
    if k < HIDDEN:
        weight_ax.imshow(W[:, k].reshape(4, 4), cmap="RdBu_r", vmin=-limit, vmax=limit)
    else:
        weight_ax.axis("off")
    chain_ax.imshow(chains[k].reshape(4, 4), cmap="Greys", vmin=0, vmax=1)
for ax in axes.flat:
    ax.set(xticks=[], yticks=[])
for ax, name in zip(axes[:, 0], ["data", "weights\n(red +)", "samples"]):
    ax.set_ylabel(name)
top.suptitle("training images, weights of each hidden unit, and samples from the model", fontsize=11)

upper, lower = bottom.subplots(2, 1, sharex=True, height_ratios=[1.6, 1])
upper.plot(epochs, likelihood, label="exact log-likelihood of the data")
upper.axhline(-np.log(30), color="C2", ls="--", label=f"best possible: log(1/30) = {-np.log(30):.2f}")
upper.axhline(-16 * np.log(2), color="0.5", ls=":", label=f"knows nothing: {-16 * np.log(2):.2f}")
upper.set(ylabel="nats per image", ylim=(-12, -2))
upper.legend(loc="center right")
lower.plot(epochs, valid, color="C1")
lower.set(title="probability that the model gives to the 30 valid images", xlabel="epoch", ylim=(0, 1))

best = likelihood.argmax()
print(f"RBM                   16 pixels, {HIDDEN} hidden units, CD-{GIBBS_STEPS}")
print(f"log-likelihood        {likelihood[0]:.2f} -> best {likelihood[best]:.2f} at epoch {epochs[best]}, "
      f"final {likelihood[-1]:.2f}")
print(f"valid images get      {valid[-1]:.1%} of the probability")
print(f"chains on a valid one {sum(shown_valid)} of {N_CHAINS}")
print(f"terms in Z            {2**HIDDEN}")
plt.show()
