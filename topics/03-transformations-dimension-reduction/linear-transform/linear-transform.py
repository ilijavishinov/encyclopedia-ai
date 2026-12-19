"""Linear transformations: what a 2x2 matrix does to the plane.

Moves a grid, the unit square, the unit circle and one vector with a matrix,
and finds the determinant, eigenvectors and singular values with the 2x2 formulas.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PRESET = "symmetric"         # any key of PRESETS, or "custom"
CUSTOM = [2, 1, 1, 1.5]      # a, b, c, d when PRESET = "custom"
THETA = 45                   # degrees, used by "rotation"
T = 1.0                      # 0 = nothing has moved yet, 1 = the full matrix
V = [1.2, 0.6]               # the vector to follow

turn = np.radians(THETA)
PRESETS = {                  # [a, b, c, d]: the columns (a, c) and (b, d) are the new basis arrows
    "identity": [1, 0, 0, 1], "scale": [1.5, 0, 0, 0.6], "shear": [1, 1, 0, 1],
    "rotation": [np.cos(turn), -np.sin(turn), np.sin(turn), np.cos(turn)],
    "reflect": [1, 0, 0, -1], "projection": [1, 0, 0, 0], "symmetric": [2, 1, 1, 1.5],
    "complex": [0.8, -1.2, 0.9, 0.6], "flip": [0, 1, 1, 0], "custom": CUSTOM,
}


def determinant(M):
    return M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]


def eigenvalues(M):
    """Roots of lambda^2 - trace * lambda + det = 0. A complex pair means: no direction is kept."""
    trace, disc = np.trace(M), np.trace(M)**2 - 4 * determinant(M)
    root = np.sqrt(complex(disc)) if disc < -1e-9 else np.sqrt(max(disc, 0))
    return np.array([(trace + root) / 2, (trace - root) / 2])


def eigenvector(M, value):
    """A unit v with (M - value I) v = 0: perpendicular to a non-zero row of M - value I."""
    R = M - value * np.eye(2)
    row = R[np.argmax(np.hypot(*R.T))]
    length = np.hypot(*row)
    return np.array([-row[1], row[0]]) / length if length > 1e-9 else None   # None: every v works


def singular_values(M):
    """Semi-axes of the ellipse: square roots of the eigenvalues of M^T M (never negative or complex)."""
    return np.sqrt(np.maximum(eigenvalues(M.T @ M), 0))


# --- compute ------------------------------------------------------------
A = np.array(PRESETS[PRESET], float).reshape(2, 2)
A_now = (1 - T) * np.eye(2) + T * A       # part of the way from "do nothing" to A
v = np.array(V, float)
Av = A_now @ v
values = eigenvalues(A)
directions = [] if np.iscomplexobj(values) else [eigenvector(A, value) for value in values]
cosine = v @ Av / (np.linalg.norm(v) * np.linalg.norm(Av) + 1e-12)
angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))

# --- draw ---------------------------------------------------------------
line = np.array([-8, 8])
circle = np.array([np.cos(np.linspace(0, 2 * np.pi, 200)), np.sin(np.linspace(0, 2 * np.pi, 200))])
square = np.array([[0, 1, 1, 0], [0, 0, 1, 1]])


def draw_plane(ax, M, names):
    """Everything is drawn by the same rule: multiply the points by M."""
    for k in range(-8, 9):
        for grid_line in (np.array([[k, k], line]), np.array([line, [k, k]])):
            ax.plot(*(M @ grid_line), color="C0", lw=1.6 if k == 0 else 0.7, alpha=0.9 if k == 0 else 0.4)
    ax.fill(*(M @ square), color="C3", alpha=0.35, label="unit square")
    ax.plot(*(M @ circle), "--", color="C6", label="unit circle")
    for tip, name, color in [(M[:, 0], names[0], "C7"), (M[:, 1], names[1], "C5"), (M @ v, names[2], "C1")]:
        ax.annotate("", tip, (0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2.5, shrinkA=0, shrinkB=0))
        ax.annotate(name, tip, xytext=(6, 6), textcoords="offset points", color=color, weight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1))
    ax.set(xlim=(-4, 4), ylim=(-4, 4), aspect="equal")
    ax.grid(False)


fig, (before, after) = plt.subplots(1, 2, figsize=(10, 5.6), layout="constrained")
draw_plane(before, np.eye(2), ["i", "j", "v"])
before.set_title("before")
draw_plane(after, A_now, ["Ai", "Aj", "Av"])
for k, (value, direction) in enumerate(zip(values, directions), 1):
    if direction is not None:
        reach = np.array([-6, 6])
        after.plot(reach * direction[0], reach * direction[1], "-.", color="C2", lw=2,
                   label=f"eigen-direction, λ{k} = {value:.2f}")
after.set_title(f"after: A = [{A[0, 0]:.2f} {A[0, 1]:.2f}; {A[1, 0]:.2f} {A[1, 1]:.2f}]"
                + (f", {T:.0%} of the way" if T < 1 else ""))
for ax in (before, after):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncols=2)

show = [f"{x:.2f}" for x in values] if directions else [f"{values[0].real:.2f} ± {values[0].imag:.2f}i"]
print(f"A                {PRESET}: {A.round(3).tolist()}")
print(f"det A            {determinant(A):.3f}   (areas are multiplied by this; negative = flipped)")
print(f"trace            {np.trace(A):.3f}")
print(f"eigenvalues      {', '.join(show)}")
print(f"singular values  {', '.join(f'{s:.2f}' for s in singular_values(A))}")
print(f"angle(v, Av)     {angle:.1f} degrees")
plt.show()
