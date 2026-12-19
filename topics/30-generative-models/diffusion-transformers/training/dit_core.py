import numpy as np
rng = np.random.default_rng(0)

class T:  # value with gradient: a minimal reverse-mode autodiff
    def __init__(self, v, parents=()): self.v, self.parents, self.g = v, parents, None
    def __add__(a, b): b = wrap(b); return T(a.v + b.v, [(a, lambda g: fit(g, a.v)), (b, lambda g: fit(g, b.v))])
    def __mul__(a, b): b = wrap(b); return T(a.v * b.v, [(a, lambda g: fit(g * b.v, a.v)), (b, lambda g: fit(g * a.v, b.v))])
    def __matmul__(a, b): return T(a.v @ b.v, [(a, lambda g: fit(g @ b.v.swapaxes(-1, -2), a.v)), (b, lambda g: fit(a.v.swapaxes(-1, -2) @ g, b.v))])
    def reshape(a, *s): return T(a.v.reshape(*s), [(a, lambda g: g.reshape(a.v.shape))])
    def swap(a, i, j): return T(a.v.swapaxes(i, j), [(a, lambda g: g.swapaxes(i, j))])
    def backward(self):
        order, seen = [], set()
        def visit(t):
            if id(t) in seen: return
            seen.add(id(t)); [visit(p) for p, _ in t.parents]; order.append(t)
        visit(self); self.g = np.ones_like(self.v)
        for t in reversed(order):
            for p, f in t.parents: d = f(t.g); p.g = d if p.g is None else p.g + d
def wrap(x): return x if isinstance(x, T) else T(np.asarray(x, np.float32))
def fit(g, v):
    while g.ndim > v.ndim: g = g.sum(0)
    for i, s in enumerate(v.shape):
        if s == 1 and g.shape[i] != 1: g = g.sum(i, keepdims=True)
    return g
def silu(a): s = 1 / (1 + np.exp(-a.v)); return T(a.v * s, [(a, lambda g: g * (s + a.v * s * (1 - s)))])
def softmax(a):
    p = np.exp(a.v - a.v.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    return T(p, [(a, lambda g: p * (g - (g * p).sum(-1, keepdims=True)))])
def norm(a):  # layer norm without learned scale: adaLN supplies scale and shift
    m = a.v.mean(-1, keepdims=True); s = np.sqrt(a.v.var(-1, keepdims=True) + 1e-5).astype(a.v.dtype); y = (a.v - m) / s
    return T(y, [(a, lambda g: (g - g.mean(-1, keepdims=True) - y * (g * y).mean(-1, keepdims=True)) / s)])

S = 12
def images(n, rng):  # ring, cross, square outline; random place and size
    c = rng.integers(0, 3, n); r = rng.uniform(2.2, 4.2, n); lo = r + 0.3; x = lo + rng.random(n) * (11 - 2 * lo); y = lo + rng.random(n) * (11 - 2 * lo)
    row, col = np.mgrid[:S, :S]; dy = row[None] - y[:, None, None]; dx = col[None] - x[:, None, None]; r = r[:, None, None]
    ring = abs(np.hypot(dx, dy) - r * 0.95)
    cross = np.where(np.maximum(abs(dx), abs(dy)) < r, np.minimum(abs(dx - dy), abs(dx + dy)) / 1.414, 9)
    square = abs(np.maximum(abs(dx), abs(dy)) - r * 0.85)
    dist = np.choose(c[:, None, None], [ring, cross, square])
    return (1.6 / (1 + np.exp((dist - 0.75) / 0.18)) - 0.5).astype(np.float32), c   # roughly -0.5 .. 1.1

def patchify(x, p): n = S // p; return x.reshape(-1, n, p, n, p).swapaxes(2, 3).reshape(-1, n * n, p * p)
def unpatchify(t, p): n = S // p; return t.reshape(-1, n, n, p, p).swapaxes(2, 3).reshape(-1, S, S)

class DiT:
    def __init__(self, p, d=32, depth=3, heads=4, seed=0, dc=12):
        rng = np.random.default_rng(seed); self.p, self.d, self.depth, self.heads, self.dc = p, d, depth, heads, dc; n = S // p
        w = lambda a, b, s=1.0: T((s * rng.normal(size=(a, b)) / np.sqrt(a)).astype(np.float32)); z = lambda *s: T(np.zeros(s, np.float32))
        self.P = dict(inp=w(p * p, d), bias=z(1, d), pos=T((0.3 * rng.normal(size=(n * n, d))).astype(np.float32)), cls=T(rng.normal(size=(4, dc)).astype(np.float32)), t1=w(16, d), t2=w(d, dc), fmod=z(dc, 2 * d), fb=z(1, 2 * d), out=z(d, p * p), ob=z(1, p * p))
        for b in range(depth): self.P |= {f"q{b}": w(d, 3 * d), f"o{b}": w(d, d), f"m1{b}": w(d, 2 * d), f"mb{b}": z(1, 2 * d), f"m2{b}": w(2 * d, d), f"ad{b}": z(dc, 6 * d), f"ab{b}": z(1, 6 * d)}
    def __call__(self, x, sigma, c, drop=None, keep=None):  # x: noisy images (B,S,S); returns denoised tokens
        P, p, d, h = self.P, self.p, self.d, self.heads; B = len(x); s = sigma[:, None, None]; sd = 0.6
        cin, cskip, cout = 1 / np.sqrt(s**2 + sd**2), sd**2 / (s**2 + sd**2), s * sd / np.sqrt(s**2 + sd**2)
        tok = patchify(x, p); n = tok.shape[1]; lo = np.log(sigma)[:, None] / 2; f = np.arange(1, 9) * 0.5; emb = np.concatenate([np.sin(lo * f), np.cos(lo * f)], 1).astype(np.float32)
        one = np.eye(4, dtype=np.float32)[c]
        cond = silu(silu(wrap(emb) @ P["t1"]) @ P["t2"] + wrap(one) @ P["cls"]).reshape(B, 1, self.dc)
        z = wrap((cin * tok).astype(np.float32)) @ P["inp"] + P["bias"] + P["pos"]
        for b in range(self.depth):
            m = (cond @ P[f"ad{b}"] + P[f"ab{b}"]).reshape(B, 6, 1, d); M = [pick(m, i) for i in range(6)]
            y = norm(z) * (M[0] + 1) + M[1]; q = (y @ P[f"q{b}"]).reshape(B, n, 3, h, d // h); Q, K, V = (pick2(q, i) for i in range(3))
            A = softmax(Q.swap(1, 2) @ K.swap(1, 2).swap(2, 3) * float(1 / np.sqrt(d // h)))
            if keep is not None: keep.append((A.v, M[2].v, M[5].v))
            z = z + (A @ V.swap(1, 2)).swap(1, 2).reshape(B, n, d) @ P[f"o{b}"] * M[2]
            y = norm(z) * (M[3] + 1) + M[4]; z = z + silu(y @ P[f"m1{b}"] + P[f"mb{b}"]) @ P[f"m2{b}"] * M[5]
        m = (cond @ P["fmod"] + P["fb"]).reshape(B, 2, 1, d)
        F = (norm(z) * (pick(m, 0) + 1) + pick(m, 1)) @ P["out"] + P["ob"]
        return F * cout + (cskip * tok).astype(np.float32), tok
def pick(m, i): return T(m.v[:, i], [(m, lambda g: spread(g, m.v, (slice(None), i)))])
def pick2(m, i): return T(m.v[:, :, i], [(m, lambda g: spread(g, m.v, (slice(None), slice(None), i)))])
def spread(g, v, idx): o = np.zeros_like(v); o[idx] = g; return o

def train(net, steps, rng, B=64, lr=3e-3, log=200, warm=200):
    ps = list(net.P.values()); m = [np.zeros_like(q.v) for q in ps]; v = [np.zeros_like(q.v) for q in ps]; ema = [q.v.copy() for q in ps]; hist, run = [], None
    for k in range(1, steps + 1):
        x, c = images(B, rng); c = np.where(rng.random(B) < 0.1, 3, c); sigma = np.exp(rng.normal(-0.4, 1.2, B)).astype(np.float32)
        noisy = x + sigma[:, None, None] * rng.normal(size=x.shape).astype(np.float32)
        D, _ = net(noisy, sigma, c); w = ((sigma**2 + 0.36) / (0.6 * sigma)**2)[:, None, None].astype(np.float32)
        e = D + wrap(-patchify(x, net.p)); L = (e * e) * w; loss = L.v.mean()
        for q in ps: q.g = None
        root = T(np.float32(loss), [(L, lambda g: np.full_like(L.v, 1 / L.v.size))]); root.backward()
        a = lr * min(1, k / warm) * 0.5 * (1 + np.cos(np.pi * k / steps))
        for i, q in enumerate(ps):
            g = q.g if q.g is not None else 0; m[i] += 0.1 * (g - m[i]); v[i] += 0.01 * (g * g - v[i]); q.v = q.v - a * (m[i] / (1 - 0.9**k)) / (np.sqrt(v[i] / (1 - 0.99**k)) + 1e-8); ema[i] += 0.002 * (q.v - ema[i])
        run = loss if run is None else 0.99 * run + 0.01 * loss
        if k % log == 0: hist.append((k, float(run))); print(net.p, k, round(float(run), 4), flush=True)
    return hist
