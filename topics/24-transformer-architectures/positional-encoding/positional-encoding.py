"""Positional encodings: sinusoids and RoPE.

Builds the sinusoidal position matrix, compares one position with all others,
and rotates one query/key pair the way RoPE does.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
D = 64            # model dimension (even)
LENGTH = 100      # number of positions shown
BASE = 10_000     # wavelengths run from 2*pi to about 2*pi*BASE
P = 40            # reference position of the similarity plot
M = 5             # RoPE: position of the query
N = 12            # RoPE: position of the key
PAIR = 4          # RoPE: which pair of dimensions is drawn, 0 to D/2 - 1

P, PAIR = min(P, LENGTH - 1), min(PAIR, D // 2 - 1)
omega = BASE ** (-2 * np.arange(D // 2) / D)      # one frequency per pair, fast to slow


def sinusoidal(positions):
    """PE matrix: even columns sin(p * omega_i), odd columns cos(p * omega_i)."""
    angles = np.outer(positions, omega)
    pe = np.empty((len(positions), D))
    pe[:, 0::2], pe[:, 1::2] = np.sin(angles), np.cos(angles)
    return pe


def rotation(angle):
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


# --- compute ------------------------------------------------------------
pe = sinusoidal(np.arange(LENGTH))
similarity = pe @ pe[P] / (D / 2)                 # every row has squared length D/2

# a shift by k positions is one fixed rotation of each (sin, cos) pair, whatever the position
k = 3
sin_cos = pe[:, 2 * PAIR:2 * PAIR + 2]
shift_error = abs(sin_cos[k:] - sin_cos[:-k] @ rotation(-k * omega[PAIR]).T).max()

# RoPE: nothing is added to the embedding; query and key are turned by position * theta
theta = omega[PAIR]
q, key = np.array([0.9, 0.25]), np.array([0.6, 0.65])
q_rotated, key_rotated = rotation(M * theta) @ q, rotation(N * theta) @ key
score = q_rotated @ key_rotated
offsets = np.arange(-30, 31)
score_by_offset = [q @ rotation(o * theta) @ key for o in offsets]   # only n - m matters

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["pe", "pe"], ["similarity", "similarity"], ["arrows", "score"]],
                             figsize=(9, 9), height_ratios=[1.3, 0.8, 1.4], layout="constrained")
image = ax["pe"].imshow(pe, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto", interpolation="nearest")
ax["pe"].axhline(P, color="k", lw=1.2)
ax["pe"].set(title=f"sinusoidal encoding (line: position {P})", xlabel="dimension", ylabel="position p")
ax["pe"].grid(False)
fig.colorbar(image, ax=ax["pe"], pad=0.01)

ax["similarity"].plot(similarity, "C0")
ax["similarity"].axvline(P, color="C1", ls="--", label=f"p = {P}")
ax["similarity"].set(title=f"similarity PE({P}) · PE(q), scaled to peak at 1", xlabel="position q",
                     xlim=(0, LENGTH - 1), ylim=(min(-0.05, similarity.min() - 0.05), 1.05))
ax["similarity"].legend()

circle = np.linspace(0, 2 * np.pi, 200)
ax["arrows"].plot(np.cos(circle), np.sin(circle), color="0.8", lw=1)
for before, after, color, name in [(q, q_rotated, "C1", f"query, turned by {M}·θ"),
                                   (key, key_rotated, "C0", f"key, turned by {N}·θ")]:
    ax["arrows"].plot(*zip((0, 0), before), "--", color=color, lw=1.5, alpha=0.6)
    ax["arrows"].annotate("", after, (0, 0), arrowprops=dict(color=color, width=2, headwidth=9, shrink=0))
    ax["arrows"].plot([], [], color=color, lw=2.5, label=name)
ax["arrows"].set(title=f"RoPE, pair {PAIR} (dashed: before)", aspect="equal",
                 xlim=(-1.15, 1.15), ylim=(-1.15, 1.5))
ax["arrows"].legend(loc="upper center", ncols=2, columnspacing=1)

ax["score"].plot(offsets, score_by_offset, "C2")
ax["score"].plot(N - M, score, "o", color="C2", ms=9, label=f"offset {N - M}: score {score:.3f}")
ax["score"].set(title="RoPE score depends only on n − m", xlabel="offset n − m", ylabel="query · key",
                ylim=(-1.1, 1.1))
ax["score"].legend(loc="lower right")

print(f"frequency of pair {PAIR:<4} {theta:.2e}")
print(f"wavelength 2π/ω        {2 * np.pi / theta:.4g} positions")
print(f"RoPE offset n - m      {N - M}")
print(f"RoPE score             {score:.3f}")
shifted = (rotation((M + 100) * theta) @ q) @ (rotation((N + 100) * theta) @ key)
print(f"  both moved by 100    {shifted:.3f}")
print(f"shift by {k} = rotation  largest error {shift_error:.0e}")
plt.show()
