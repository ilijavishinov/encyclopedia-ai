"""Autoencoders: squeeze images through a narrow code and rebuild them.

Trains an encoder and a decoder on small pictures of a moving blob, then looks
at the codes it invented, at the reconstructions and at pictures decoded from new codes.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CODE_SIZE = 2          # bottleneck width d (1 to 3)
HIDDEN = 32            # width of the hidden layers
ACTIVATION = "tanh"    # tanh, linear (then it can do little more than PCA)
INPUT_NOISE = 0.0      # denoising autoencoder: noise added to the input only
LEARNING_RATE = 0.005
EPOCHS = 600           # the page starts with 25 epochs already done
N_IMAGES, BATCH = 300, 16
SIDE = 12              # images have 12 x 12 pixels
SEED = 0

act = np.tanh if ACTIVATION == "tanh" else lambda z: z
act_slope = (lambda a: 1 - a**2) if ACTIVATION == "tanh" else np.ones_like   # in terms of the output a
rng = np.random.default_rng(SEED)


def blob_images(n):
    """Gaussian blobs at a random position (u, v) with a random size: only 3 degrees of freedom."""
    u, v = rng.uniform(1.5, SIDE - 1.5, (2, n, 1, 1))
    size = rng.uniform(1, 1.8, (n, 1, 1))
    row, col = np.mgrid[:SIDE, :SIDE]
    return np.exp(-((col - u)**2 + (row - v)**2) / (2 * size**2)).reshape(n, -1), u.ravel(), v.ravel()


def encode(x):
    hidden = act(x @ W[0] + b[0])
    return hidden, hidden @ W[1] + b[1]                        # the code itself is linear


def decode(z):
    hidden = act(z @ W[2] + b[2])
    return hidden, 1 / (1 + np.exp(-(hidden @ W[3] + b[3])))   # pixels lie between 0 and 1


def gradients(x_in, x):
    """Backpropagation of the mean squared error, from the output pixels to the first layer."""
    h1, z = encode(x_in)
    h2, x_hat = decode(z)
    inputs = [x_in, h1, z, h2]
    delta = 2 * (x_hat - x) / x.size * x_hat * (1 - x_hat)
    grads = [None] * 4
    for i in (3, 2, 1, 0):
        grads[i] = (inputs[i].T @ delta, delta.sum(0))
        if i > 0:
            slope = 1 if i == 2 else act_slope(inputs[i])      # no activation on the code
            delta = (delta @ W[i].T) * slope
    return [g[0] for g in grads] + [g[1] for g in grads], np.mean((x_hat - x)**2)


# --- train with Adam ----------------------------------------------------
X, u, v = blob_images(N_IMAGES)
sizes = [SIDE**2, HIDDEN, CODE_SIZE, HIDDEN, SIDE**2]
W = [rng.normal(0, 1 / np.sqrt(a), (a, c)) for a, c in zip(sizes, sizes[1:])]
b = [np.zeros(c) for c in sizes[1:]]
params = W + b
m, s = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
history, step = [], 0
for epoch in range(EPOCHS):
    batches = np.split(rng.permutation(N_IMAGES), range(BATCH, N_IMAGES, BATCH))
    total = 0
    for batch in batches:
        x = X[batch]
        x_in = np.clip(x + rng.normal(0, INPUT_NOISE, x.shape), 0, 1) if INPUT_NOISE else x
        grads, loss = gradients(x_in, x)
        total += loss * len(batch)
        step += 1
        for p, g, mi, si in zip(params, grads, m, s):
            mi += 0.1 * (g - mi)
            si += 0.001 * (g**2 - si)
            p -= LEARNING_RATE * (mi / (1 - 0.9**step)) / (np.sqrt(si / (1 - 0.999**step)) + 1e-8)
    history.append(total / N_IMAGES)

# --- draw ---------------------------------------------------------------
codes = encode(X)[1]
across = codes[:, 1] if CODE_SIZE > 1 else v
low, high = np.percentile(codes, [5, 95], axis=0)
path = codes.mean(0) + np.linspace(-0.5, 0.5, 8)[:, None] * (high - low)   # new codes on a line
path_across = path[:, 1] if CODE_SIZE > 1 else np.full(8, v.mean())

fig = plt.figure(figsize=(9, 8), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1.25, 1])
left, right = top.subplots(1, 2, width_ratios=[1.3, 1])
dots = left.scatter(codes[:, 0], across, c=u, s=18, cmap="viridis")
left.plot(path[:, 0], path_across, "o-", color="C1", mfc="white", ms=7)
left.set(title="the code of every image (line: 8 new codes, decoded below)", xlabel="code z1",
         ylabel="code z2" if CODE_SIZE > 1 else "true v (not a code)")
top.colorbar(dots, ax=left, label="true horizontal blob position u")
right.plot(np.arange(1, EPOCHS + 1), history)
right.set(title="mean squared error of the rebuilt images", xlabel="epoch", ylim=(0, None))

examples = X[:8]
rows = {"input": examples, "rebuilt": decode(encode(examples)[1])[1], "decoded\nnew codes": decode(path)[1]}
for axes, (name, images) in zip(bottom.subplots(3, 8), rows.items()):
    for a, image in zip(axes, images):
        a.imshow(image.reshape(SIDE, SIDE), vmin=0, vmax=1)
        a.set(xticks=[], yticks=[])
    axes[0].set_ylabel(name)

print(f"network             {' - '.join(map(str, sizes))}, {ACTIVATION}")
print(f"compression         {SIDE**2} pixels -> {CODE_SIZE} numbers")
for epoch in sorted({min(25, EPOCHS), EPOCHS}):
    print(f"recon MSE           {history[epoch - 1]:.5f} after {epoch} epochs")
print(f"always the average  {np.mean((X - X.mean(0))**2):.5f}")
plt.show()
