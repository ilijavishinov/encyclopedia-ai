"""DDPG, TD3 & SAC on a cart that moves along a rail.

Three actor–critic methods for continuous actions, written in NumPy. The world
is simple enough to compute the true values, so we can see how far the critics
overestimate and which agents escape from the small hill of reward.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
REWARD_NOISE = 1.0     # standard deviation of the noise on every reward
EXPLORATION = 0.3      # action noise of DDPG and TD3
TEMPERATURE = 0.05     # entropy weight α of SAC
STEPS = 3000           # steps in the world (the page goes on to 4000)
RUNS = 5               # independent agents per method
SEED = 0
METHODS = {            # repairs of TD3, and whether the policy is random (SAC)
    "DDPG": dict(twin=False, delay=False, smooth=False, sac=False, color="C3"),
    "TD3": dict(twin=True, delay=True, smooth=True, sac=False, color="C0"),
    "SAC": dict(twin=True, delay=False, smooth=False, sac=True, color="C2"),
}

GAMMA, MOVE, SLIP, EFFORT = 0.9, 0.25, 0.03, 0.05     # discount, reach, position noise, cost of moving
HIDDEN, BATCH, TAU, WARM_UP = 24, 32, 0.02, 500
CRITIC_RATE, ACTOR_RATE = 3e-3, 1e-3


def hills(x):
    return np.exp(-(((x - 0.6) / 0.3) ** 2)) + 0.5 * np.exp(-(((x + 0.6) / 0.25) ** 2))


class Network:
    """Many copies of a small ReLU network at once. All weights live in one array, which keeps Adam short."""

    def __init__(self, copies, sizes, rng, last=1.0):
        self.shapes = list(zip(sizes, sizes[1:]))
        parts = []
        for i, (a, b) in enumerate(self.shapes):
            scale = np.sqrt(2 / a) * (last if i == len(self.shapes) - 1 else 1)
            parts += [scale * rng.normal(size=(*copies, a * b)), np.zeros((*copies, b))]
        self.all = np.concatenate(parts, -1)
        self.m, self.v, self.t = np.zeros_like(self.all), np.zeros_like(self.all), 0
        self.grad = np.zeros_like(self.all)
        self.layers, self.grads = self.views(self.all), self.views(self.grad)

    def views(self, flat):
        out, k = [], 0
        for a, b in self.shapes:
            W, bias = flat[..., k:k + a * b], flat[..., k + a * b:k + a * b + b]
            out.append((W.reshape(*flat.shape[:-1], a, b), bias[..., None, :]))
            k += a * b + b
        return out

    def copy(self):
        new = object.__new__(Network)
        new.shapes, new.all = self.shapes, self.all.copy()
        new.layers = new.views(new.all)
        return new

    def __call__(self, x):
        self.x = [x]
        for i, (W, b) in enumerate(self.layers):
            x = x @ W + b
            if i < len(self.layers) - 1:
                x = np.maximum(x, 0)
            self.x.append(x)
        return x

    def backward(self, d):
        """Back-propagate d loss / d output; stores the weight gradients and returns d loss / d input."""
        for i in reversed(range(len(self.layers))):
            gW, gb = self.grads[i]
            gW[...] = np.swapaxes(self.x[i], -1, -2) @ d
            gb[...] = d.sum(-2, keepdims=True)
            d = d @ np.swapaxes(self.layers[i][0], -1, -2)
            if i:
                d = d * (self.x[i] > 0)
        return d

    def adam(self, rate):
        self.t += 1
        self.m += 0.1 * (self.grad - self.m)
        self.v += 0.001 * (self.grad**2 - self.v)
        self.all -= rate * self.m / (1 - 0.9**self.t) / (np.sqrt(self.v / (1 - 0.999**self.t)) + 1e-8)

    def follow(self, other):
        self.all += TAU * (other.all - self.all)


# --- true values on a grid, for comparison --------------------------------
X = np.linspace(-1, 1, 61)


def true_q(V, x, a):
    q = -EFFORT * a**2
    for z, w in [(-1.5, 0.1), (-0.5, 0.4), (0.5, 0.4), (1.5, 0.1)]:
        x2 = np.clip(x + MOVE * a + SLIP * z, -1, 1)
        q = q + w * (hills(x2) + GAMMA * np.interp(x2, X, V))
    return q


def value_of(policy):
    V = np.zeros(len(X))
    for _ in range(90):
        V = true_q(V, X, policy)
    return V


def train(rng, twin, delay, smooth, sac, color):
    critics = Network((2 if twin else 1, RUNS), [2, HIDDEN, HIDDEN, 1], rng)
    actor = Network((RUNS,), [1, HIDDEN, HIDDEN, 2 if sac else 1], rng, last=0.1)
    old_critics, old_actor = critics.copy(), actor.copy()        # slowly moving targets
    memory, who = np.zeros((RUNS, STEPS, 4)), np.arange(RUNS)[:, None]
    x, log = rng.uniform(-1, 1, RUNS), []

    def sample(s):
        """SAC's random action, squashed to [-1, 1], with its log-probability."""
        out = actor(s)
        mean, log_sd = out[..., :1], np.clip(out[..., 1:], -4, 1)
        e = rng.normal(size=mean.shape)
        a = np.tanh(mean + np.exp(log_sd) * e)
        return a, -0.5 * e**2 - log_sd - 0.919 - np.log(1 - a**2 + 1e-6), np.exp(log_sd) * e

    for t in range(STEPS):
        here = x[:, None, None]
        if t < WARM_UP:
            a = rng.uniform(-1, 1, RUNS)
        elif sac:
            a = sample(here)[0][:, 0, 0]
        else:
            a = np.clip(np.tanh(actor(here))[:, 0, 0] + EXPLORATION * rng.normal(size=RUNS), -1, 1)
        x2 = np.clip(x + MOVE * a + SLIP * rng.normal(size=RUNS), -1, 1)
        r = hills(x2) - EFFORT * a**2 + REWARD_NOISE * rng.normal(size=RUNS)
        memory[:, t] = np.c_[x, a, r, x2]
        x = x2 if (t + 1) % 15 else rng.uniform(-1, 1, RUNS)
        if t < BATCH:
            continue
        s, a, r, s2 = np.split(memory[who, rng.integers(0, t + 1, (RUNS, BATCH))], 4, axis=-1)
        # 1. targets
        bonus = 0.0
        if sac:
            a2, logp, _ = sample(s2)
            bonus = -TEMPERATURE * logp
        else:
            a2 = np.tanh(old_actor(s2))
            if smooth:
                a2 = np.clip(a2 + np.clip(0.2 * rng.normal(size=a2.shape), -0.5, 0.5), -1, 1)
        y = r + GAMMA * (old_critics(np.concatenate([s2, a2], -1)).min(0) + bonus)
        # 2. critics: least squares toward the targets
        critics.backward(2 * (critics(np.concatenate([s, a], -1)) - y) / BATCH)
        critics.adam(CRITIC_RATE)
        # 3. actor: uphill on the critic's landscape
        if not delay or t % 2 == 0:
            if sac:
                a, _, shift = sample(s)
                q = critics(np.concatenate([s, a], -1))
                slope = critics.backward(np.ones_like(q))[..., 1:]
                slope = np.where(q[0] < q[1], slope[0], slope[1])
                du = TEMPERATURE * 2 * a - slope * (1 - a**2)
                d = np.concatenate([du, du * shift - TEMPERATURE], -1)
            else:
                a = np.tanh(actor(s))
                q = critics(np.concatenate([s, a], -1))
                d = -critics.backward(np.ones_like(q))[0, ..., 1:] * (1 - a**2)
            actor.backward(d / BATCH)
            actor.adam(ACTOR_RATE)
            old_critics.follow(critics)
            old_actor.follow(actor)
        if (t + 1) % 100 == 0:
            grid = np.broadcast_to(X[None, :, None], (RUNS, len(X), 1))
            mu = np.tanh(actor(grid)[..., :1])
            promised = critics(np.concatenate([grid, mu], -1)).min(0)[..., 0]
            V = [value_of(m) for m in mu[..., 0]]
            real = np.array([true_q(v, X, m) for v, m in zip(V, mu[..., 0])])
            log.append((np.mean(V, 1), (promised - real).mean(1)))
    return np.array(log), critics, actor


# --- compute ------------------------------------------------------------
A = np.linspace(-1, 1, 41)
best = np.zeros(len(X))
for _ in range(120):
    table = np.array([true_q(best, X, a) for a in A])
    best = table.max(0)
results = {m: train(np.random.default_rng(SEED), **setup) for m, setup in METHODS.items()}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["DDPG", "TD3", "SAC", "truth"], ["return"] * 2 + ["bias"] * 2], figsize=(11, 6.5),
                             layout="constrained")
style = dict(origin="lower", extent=(-1, 1, -1, 1), vmin=1, vmax=12)
ax["truth"].imshow(table, **style)
ax["truth"].plot(X, A[table.argmax(0)], "k", lw=2.5)
ax["truth"].set_title("truth and best action")
print(f"{'method':<8}{'return / best in each run':<38}{'critic - truth: step 1000':>26}{'end':>8}")
steps = np.arange(1, STEPS // 100 + 1) * 100
for name, (log, critics, actor) in results.items():
    color = METHODS[name]["color"]
    s, a = np.meshgrid(X, A)
    pairs = np.broadcast_to(np.c_[s.ravel(), a.ravel()], (RUNS, s.size, 2))
    ax[name].imshow(critics(pairs).min(0)[0, :, 0].reshape(s.shape), **style)
    ax[name].plot(X, np.tanh(actor(np.broadcast_to(X[None, :, None], (RUNS, len(X), 1)))[0, :, 0]), color="C1", lw=2.5)
    ax[name].set_title(f"{name}: critic and actor (run 1)")
    ax["return"].plot(steps, log[:, 0] / best.mean(), color=color, lw=1.3, label=[name] + [None] * (RUNS - 1))
    ax["bias"].plot(steps, log[:, 1].mean(1), color=color, lw=2.5, label=name)
    shares = "  ".join(f"{v:.0%}" for v in log[-1, 0] / best.mean())
    print(f"{name:<8}{shares:<38}{log[min(9, len(log) - 1), 1].mean():>+26.2f}{log[-1, 1].mean():>+8.2f}")
for key in ("DDPG", "TD3", "SAC", "truth"):
    ax[key].grid(False)
    ax[key].set(xlabel="position", ylabel="action" if key == "DDPG" else "")
ax["return"].set(title="return of every run, relative to the best possible", xlabel="steps in the world", ylim=(0, 1.05))
ax["return"].legend(loc="center right")
ax["bias"].axhline(0, color="k", lw=1)
ax["bias"].set(title="critic's promise minus the truth (mean of the runs)", xlabel="steps in the world")
plt.show()
