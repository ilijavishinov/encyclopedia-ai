"""Classic CNN architectures: where the weights and the multiplications are.

Rebuilds seven famous networks layer by layer and counts, for every layer,
its weights, its multiplications and how far it sees (receptive field).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ARCHITECTURE = "VGG-16"   # any key of NETWORKS
SIDE = 224                # input side in pixels (LeNet-5 always uses 32)
WIDTH = 1.0               # multiplies the number of channels
GLOBAL_POOLING = False    # replace hidden fully connected layers by global average pooling
SEPARABLE = False         # split every convolution of 3x3 or larger into depthwise + 1x1


class Net:
    """Tracks side, channels and receptive field while layers are added."""

    def __init__(self, side, channels, width=1.0, pooling=False, separable=False):
        self.side, self.channels, self.width = side, channels, width
        self.pooling, self.separable = pooling, separable
        self.field, self.jump, self.layers = 1, 1, []

    def w(self, n):
        return max(1, round(n * self.width))

    def add(self, name, weights=0, mults=0):
        self.layers.append((name, weights, mults, self.side, self.channels, self.field))

    def slide(self, k, stride, pad):
        self.side = (self.side + 2 * pad - k) // stride + 1
        self.field += (k - 1) * self.jump
        self.jump *= stride

    def conv(self, k, out, stride=1, pad=None, depthwise=False, extra=2, name=None):
        """extra: values per output channel besides the filter (1 bias, or 2 for batch norm)."""
        c = self.channels
        self.slide(k, stride, (k - 1) // 2 if pad is None else pad)
        self.channels = out
        if self.separable and k >= 3 and not depthwise and c > 3:
            weights, values = k * k * c + c * out, 2 * c + 2 * out
        else:
            weights, values = k * k * c * out // (c if depthwise else 1), extra * out
        self.add(name or f"{k}x{k} conv", weights + values, weights * self.side**2)

    def pool(self, k, stride, pad=0):
        self.slide(k, stride, pad)
        self.add(f"{k}x{k} pool")

    def head(self, side=1, hidden=(), classes=1000):
        if self.pooling or not hidden:
            side, hidden = 1, ()
            self.add("global pool")
        inputs = self.channels * side**2
        self.side = 1
        for n in [self.w(h) for h in hidden] + [classes]:
            self.channels = n
            self.add("fully connected", inputs * n + n, inputs * n)
            inputs = n

    def block(self, name, build):
        """Run `build`, then show everything it added as one layer."""
        start = len(self.layers)
        build()
        part, self.layers = self.layers[start:], self.layers[:start]
        self.add(name, sum(p[1] for p in part), sum(p[2] for p in part))


def lenet(n):
    for out in (6, 16):
        n.conv(5, n.w(out), pad=0, extra=1)
        n.pool(2, 2)
    n.head(5, (120, 84), classes=10)


def alexnet(n):
    n.conv(11, n.w(64), stride=4, pad=2, extra=1), n.pool(3, 2)
    n.conv(5, n.w(192), extra=1), n.pool(3, 2)
    for out in (384, 256, 256):
        n.conv(3, n.w(out), extra=1)
    n.pool(3, 2), n.head(6, (4096, 4096))


def vgg(n):
    for repeat, out in [(2, 64), (2, 128), (3, 256), (3, 512), (3, 512)]:
        for _ in range(repeat):
            n.conv(3, n.w(out), extra=1)
        n.pool(2, 2)
    n.head(7, (4096, 4096))


def googlenet(n):
    n.conv(7, n.w(64), stride=2), n.pool(3, 2, 1), n.conv(1, n.w(64)), n.conv(3, n.w(192)), n.pool(3, 2, 1)
    modules = {
        "3a": (64, 96, 128, 16, 32, 32), "3b": (128, 128, 192, 32, 96, 64), "4a": (192, 96, 208, 16, 48, 64),
        "4b": (160, 112, 224, 24, 64, 64), "4c": (128, 128, 256, 24, 64, 64),
        "4d": (112, 144, 288, 32, 64, 64), "4e": (256, 160, 320, 32, 128, 128),
        "5a": (256, 160, 320, 32, 128, 128), "5b": (384, 192, 384, 48, 128, 128)}

    def module(sizes):   # four branches side by side: 1x1, 1x1-3x3, 1x1-5x5, pool-1x1
        one, r3, three, r5, five, proj = [n.w(s) for s in sizes]
        inputs, field, fields = n.channels, n.field, []
        for branch in [[(1, one)], [(1, r3), (3, three)], [(1, r5), (5, five)], [(1, proj)]]:
            n.channels, n.field = inputs, field
            for k, out in branch:
                n.conv(k, out)
            fields.append(n.field)
        n.channels, n.field = one + three + five + proj, max(fields)

    for name, sizes in modules.items():
        if name in ("4a", "5a"):
            n.pool(3, 2, 1)
        n.block(f"Inception {name}", lambda: module(sizes))
    n.head()


def resnet50(n):
    n.conv(7, n.w(64), stride=2), n.pool(3, 2, 1)

    def bottleneck(width, stride, first):
        inputs = n.channels
        n.conv(1, width), n.conv(3, width, stride=stride), n.conv(1, 4 * width)
        if first:        # 1x1 convolution on the skip connection
            n.add("skip", inputs * 4 * width + 8 * width, inputs * 4 * width * n.side**2)

    for repeat, out, stride in [(3, 64, 1), (4, 128, 2), (6, 256, 2), (3, 512, 2)]:
        for i in range(repeat):
            n.block("bottleneck", lambda: bottleneck(n.w(out), 1 if i else stride, i == 0))
    n.head()


def mobilenet(n):
    n.conv(3, n.w(32), stride=2)
    for out, stride in [(64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2), *[(512, 1)] * 5,
                        (1024, 2), (1024, 1)]:
        n.block("depthwise + 1x1",
                lambda: (n.conv(3, n.channels, stride, depthwise=True), n.conv(1, n.w(out))))
    n.head()


def efficientnet(n):
    n.conv(3, n.w(32), stride=2)

    def mbconv(expand, k, out, stride):
        inputs, wide = n.channels, n.channels * expand
        if expand > 1:
            n.conv(1, wide)
        n.conv(k, wide, stride, depthwise=True)
        squeeze = max(1, inputs // 4)                 # squeeze-and-excitation: two tiny dense layers
        n.add("SE", 2 * wide * squeeze + wide + squeeze, 2 * wide * squeeze)
        n.conv(1, out)

    for expand, out, repeat, stride, k in [(1, 16, 1, 1, 3), (6, 24, 2, 2, 3), (6, 40, 2, 2, 5),
                                           (6, 80, 3, 2, 3), (6, 112, 3, 1, 5), (6, 192, 4, 2, 5),
                                           (6, 320, 1, 1, 3)]:
        for i in range(repeat):
            n.block(f"MBConv {k}x{k}", lambda: mbconv(expand, k, n.w(out), 1 if i else stride))
    n.conv(1, n.w(1280)), n.head()


NETWORKS = {  # name: (builder, published top-1 accuracy on ImageNet in %)
    "LeNet-5": (lenet, None), "AlexNet": (alexnet, 56.5), "VGG-16": (vgg, 71.5),
    "GoogLeNet": (googlenet, 69.8), "ResNet-50": (resnet50, 76.1), "MobileNet v1": (mobilenet, 70.6),
    "EfficientNet-B0": (efficientnet, 77.7)}


def build(name, side=224, **changes):
    net = Net(32 if name == "LeNet-5" else side, 1 if name == "LeNet-5" else 3, **changes)
    NETWORKS[name][0](net)
    table = np.array([layer[1:3] for layer in net.layers], float)
    return net, table[:, 0], table[:, 1]


# --- count ---------------------------------------------------------------
net, weights, mults = build(ARCHITECTURE, SIDE, width=WIDTH, pooling=GLOBAL_POOLING, separable=SEPARABLE)
originals = {name: build(name)[1:] for name in NETWORKS}

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), layout="constrained")
x = np.arange(len(weights))
top.bar(x, 100 * weights / weights.sum(), color="C6", label="share of weights (%)")
top.bar(x, -100 * mults / mults.sum(), color="C3", label="share of multiplications (%)")
top.axhline(0, color="k", lw=0.8)
labels = [f"{name}  {side}²×{channels}" for name, _, _, side, channels, _ in net.layers]
top.set_xticks(x, labels, rotation=60, ha="right", fontsize=7)
top.yaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}")
top.set_title(f"{ARCHITECTURE}: {weights.sum() / 1e6:.1f} million weights, "
              f"{mults.sum() / 1e9:.2f} billion multiplications")
top.legend(loc="upper left")
for name, (w, m) in originals.items():
    if NETWORKS[name][1]:
        at, area = (m.sum(), NETWORKS[name][1]), w.sum() / 1e5
        bottom.scatter(*at, s=area, color="C1" if name == ARCHITECTURE else "C0", alpha=0.6)
        bottom.annotate(name, at, xytext=(0, 9 + np.sqrt(area) / 2), textcoords="offset points",
                        ha="center", fontsize=9)
bottom.axvline(mults.sum(), color="C1", ls="--", lw=1.2)
bottom.set(xscale="log", ylim=(52, 84), ylabel="top-1 accuracy (%)",
           xlabel="multiplications per image (circle area = weights, dashed = your settings)")

print(f"{'as designed':<17}{'weights':>14}{'multiplications':>18}")
for name, (w, m) in originals.items():
    print(f"{name:<17}{w.sum():>14,.0f}{m.sum():>18,.0f}")
print(f"\nyour {ARCHITECTURE}: {weights.sum():,.0f} weights, {mults.sum():,.0f} multiplications")
dense = sum(layer[1] for layer in net.layers if layer[0] == "fully connected")
print(f"in fully connected layers: {dense / weights.sum():.0%} of the weights")
print(f"receptive field: {net.field} px")
plt.show()
