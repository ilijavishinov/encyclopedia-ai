"""Sampling theorem and aliasing: samples, sinc reconstruction, the folded spectrum and a strided zone plate.

A sum of sines is (optionally) low-pass filtered, sampled fs times per second and rebuilt with sinc pulses.
Components above fs/2 come back at |f - k fs|. The image part subsamples a zone plate with and without a blur.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
F = 7.0            # signal frequency (Hz)
FS = 10.0          # sampling rate (samples per second)
WAVE = "sine"      # "sine", "two" (1 Hz tone + sine at F) or "square" (first 20 odd harmonics)
FILT = "none"      # "none", "ideal" (low-pass at FS/2) or "butter" (Butterworth order 4, cut-off 0.4 FS)
STRIDE = 3         # image stride (1-8)

T0, T1, TW = -8.0, 10.0, 2.0   # samples cover [T0, T1]; the plots show [0, TW]


def components():
    if WAVE == "sine":
        return np.array([F]), np.array([1.0])
    if WAVE == "two":
        return np.array([1.0, F]), np.array([1.0, 0.6])
    k = 2 * np.arange(20) + 1
    return k * F, 4 / (np.pi * k)


def gain(f):
    """Complex frequency response of the filter in front of the sampler."""
    f = np.asarray(f, float)
    if FILT == "none":
        return np.ones_like(f, complex)
    if FILT == "ideal":
        return (f < FS / 2).astype(complex)
    n, wc = 4, 0.4 * FS
    poles = np.exp(1j * np.pi * (2 * np.arange(1, n + 1) + n - 1) / (2 * n))   # Butterworth poles on the unit circle
    return 1 / np.prod(1j * f[..., None] / wc - poles, axis=-1)


freqs, amps = components()
H = gain(freqs)
signal = lambda t, a=amps * np.abs(H), ph=np.angle(H): (a * np.sin(2 * np.pi * freqs * t[:, None] + ph)).sum(1)
original = lambda t: (amps * np.sin(2 * np.pi * freqs * t[:, None])).sum(1)

tn = np.arange(np.ceil(T0 * FS), np.floor(T1 * FS) + 1) / FS        # sample instants
xn = signal(tn)
t = np.linspace(0, TW, 700)
recon = (xn * np.sinc(FS * t[:, None] - FS * tn)).sum(1)             # Whittaker-Shannon: one sinc per sample
rmse = np.sqrt(np.mean((recon - signal(t)) ** 2))
alias = lambda f: np.abs(f - FS * np.round(f / FS))                   # where a frequency lands after sampling

# --- the image: a zone plate whose local frequency grows linearly with the radius ---
N = 160
ZK = 0.45 / (np.sqrt(2) * N / 2)
yy, xx = np.mgrid[0:N, 0:N] - N / 2
zone = 0.5 + 0.5 * np.cos(np.pi * ZK * (xx ** 2 + yy ** 2))


def gaussian_blur(img, sd):
    r = int(np.ceil(3 * sd)); k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sd ** 2)); k /= k.sum()
    pad = np.pad(img, r, mode="edge")
    rows = np.stack([pad[:, i:i + img.shape[1]] for i in range(2 * r + 1)], -1) @ k        # blur along x
    return np.stack([rows[i:i + img.shape[0], :] for i in range(2 * r + 1)], -1) @ k      # then along y


plain = zone[::STRIDE, ::STRIDE]
blurred = gaussian_blur(zone, STRIDE / 2)[::STRIDE, ::STRIDE] if STRIDE > 1 else plain
r = np.hypot(xx, yy)[::STRIDE, ::STRIDE]
ideal = np.where(ZK * r < 0.5 / STRIDE, plain, 0.5)                  # stripes the coarse grid can show, others grey
err = lambda im: np.sqrt(np.mean((im - ideal) ** 2)) / np.sqrt(0.125)

fig = plt.figure(figsize=(12, 7.2), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 0.9])
a1, a2 = top.subplots(1, 2)
if FILT != "none":
    a1.plot(t, original(t), color="0.6", lw=1, label="before the filter")
a1.plot(t, signal(t), color="C0", lw=1.6, label="sampled signal")
shown = (tn >= 0) & (tn <= TW)
a1.plot(tn[shown], xn[shown], "o", color="k", ms=4, label="samples")
a1.plot(t, recon, "--", color="C1", lw=2, label="sinc reconstruction")
a1.set(xlabel="time t (s)", ylabel="x(t)", title=f"fs = {FS:g} Hz, f appears at {alias(F):.2f} Hz")
a1.set_ylim(-1.7, 2.3); a1.legend(fontsize=8, loc="upper center", ncol=2)
fmax = max(2.2 * FS, 1.15 * min(F * (5 if WAVE == "square" else 1), 60), 6)
a2.axvspan(0, FS / 2, color="C2", alpha=0.12, label="kept band 0 ... fs/2")
for k in range(1, int(fmax / (FS / 2)) + 1):
    a2.axvline(k * FS / 2, color="0.6", ls="--" if k % 2 else "-", lw=1)
keep = freqs <= fmax
a2.vlines(freqs[keep], 0, (amps * np.abs(H))[keep], color="C0", lw=3, label="component")
up = (freqs >= FS / 2) & (amps * np.abs(H) > 0.01)
a2.vlines(alias(freqs[up]), 0, (amps * np.abs(H))[up], color="C1", lw=3, alpha=0.85, label="its alias")
if FILT != "none":
    ff = np.linspace(0, fmax, 300); a2.plot(ff, np.abs(gain(ff)), color="C4", label="filter gain |H(f)|")
a2.set(xlim=(0, fmax), ylim=(0, 1.3), xlabel="frequency (Hz)", ylabel="amplitude"); a2.legend(fontsize=8)
b = bottom.subplots(1, 3)
for ax, im, title in [(b[0], zone, "zone plate"), (b[1], plain, f"stride {STRIDE}, no blur: error {err(plain):.0%}"),
                      (b[2], blurred, f"blur (sd {STRIDE / 2:g}), then stride: error {err(blurred):.0%}")]:
    ax.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest"); ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)

print(f"Nyquist frequency fs/2 = {FS / 2:g} Hz; the component at {F:g} Hz appears at {alias(F):.2f} Hz")
print(f"components folded (above fs/2, not filtered out): {up.sum()} of {len(freqs)}")
print(f"reconstruction error vs the sampled signal (RMS): {rmse:.4f}")
print(f"image, stride {STRIDE}: error vs an ideal low-pass downsample {err(plain):.0%} without blur, "
      f"{err(blurred):.0%} with blur")
plt.show()
