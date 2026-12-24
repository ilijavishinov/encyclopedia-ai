"""Multi-object tracking by detection: Kalman prediction, IoU matching, track birth and death (SORT, ByteTrack).

Six boxes move in a 100 x 60 field with a pillar in the middle; a simulated detector adds noise, misses,
false alarms and weak boxes behind the pillar. Both trackers are scored with MOTA and a one-threshold HOTA.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment   # the Hungarian algorithm (see the bipartite-matching page)

# --- knobs (same as on the page) ---------------------------------------
SIG = 0.8        # detector noise: SD of the box position
MISS = 0.1       # miss rate outside the pillar
FA = 1.0         # false alarms per frame
OCC = 12         # pillar width (0 = no pillar)
IOU_MIN = 0.3    # matching threshold
SEED = 1
FW, FH, NOBJ, T, MIN_HITS, MAX_AGE, HI = 100, 60, 6, 240, 3, 12, 0.5
QP, QV = 0.05, 0.02                      # process noise of position and velocity


def simulate(rng):
    a, s = 2 * np.pi * rng.random(NOBJ), 0.7 + 0.6 * rng.random(NOBJ)
    pos = np.c_[10 + 80 * rng.random(NOBJ), 8 + 44 * rng.random(NOBJ)]
    vel, size = np.c_[s * np.cos(a), s * np.sin(a)], np.c_[6 + 3 * rng.random(NOBJ), 8 + 4 * rng.random(NOBJ)]
    gt, dets = [], []
    for f in range(T):
        if f:
            vel += 0.04 * rng.standard_normal((NOBJ, 2))
            sp = np.linalg.norm(vel, axis=1, keepdims=True)
            vel *= np.clip(sp, 0.5, 1.5) / sp
            pos += vel
            for k, lim in ((0, FW), (1, FH)):           # bounce off the walls
                out = (pos[:, k] < size[:, k] / 2) | (pos[:, k] > lim - size[:, k] / 2)
                vel[out, k] *= -1
                pos[:, k] = np.clip(pos[:, k], size[:, k] / 2, lim - size[:, k] / 2)
        hidden = (OCC > 0) & (np.abs(pos[:, 0] - FW / 2) < OCC / 2)
        u, sc = rng.random(NOBJ), rng.random(NOBJ)
        seen = np.where(hidden, u < 0.5, u >= MISS)
        d = [(*(pos[i] + SIG * rng.standard_normal(2)), *size[i], 0.15 + 0.3 * sc[i] if hidden[i] else 0.55 + 0.45 * sc[i])
             for i in range(NOBJ) if seen[i]]
        d += [(4 + 92 * rng.random(), 5 + 50 * rng.random(), 6 + 3 * rng.random(), 8 + 4 * rng.random(),
               0.1 + 0.5 * rng.random()) for _ in range(rng.poisson(FA))]
        gt.append(np.c_[pos, size].copy())
        dets.append(np.array(d).reshape(-1, 5))
    return gt, dets


def iou(A, B):                                         # boxes as rows (cx, cy, w, h); returns |A| x |B|
    lo = np.maximum(A[:, None, :2] - A[:, None, 2:4] / 2, B[None, :, :2] - B[None, :, 2:4] / 2)
    hi = np.minimum(A[:, None, :2] + A[:, None, 2:4] / 2, B[None, :, :2] + B[None, :, 2:4] / 2)
    inter = np.prod(np.clip(hi - lo, 0, None), axis=2)
    return inter / (np.prod(A[:, 2:4], 1)[:, None] + np.prod(B[:, 2:4], 1)[None, :] - inter)


def match(boxes, dets, thr):
    if len(boxes) == 0 or len(dets) == 0:
        return [], list(range(len(boxes))), list(range(len(dets)))
    q = iou(boxes, dets)
    r, c = linear_sum_assignment(np.where(q >= thr, 1 - q, 1e3))
    pairs = [(i, j) for i, j in zip(r, c) if q[i, j] >= thr]
    return pairs, [i for i in range(len(boxes)) if i not in {p[0] for p in pairs}], \
        [j for j in range(len(dets)) if j not in {p[1] for p in pairs}]


def track(dets, byte):
    F, Q, Rm = np.array([[1, 1], [0, 1]]), np.diag([QP, QV]), SIG**2 + 0.1
    tracks, nxt, outs = [], 1, []
    for D in dets:
        for t in tracks:                               # predict: one 2-state Kalman filter per axis
            t["s"] = t["s"] @ F.T
            t["P"] = F @ t["P"] @ F.T + Q
            t["since"] += 1
        boxes = np.array([[*t["s"][:, 0], *t["wh"]] for t in tracks]).reshape(-1, 4)

        def update(t, d):
            K = t["P"][:, :, 0] / (t["P"][:, 0, 0] + Rm)[:, None]     # gain per axis (2 axes x 2 states)
            t["s"] = t["s"] + K * (d[:2] - t["s"][:, 0])[:, None]
            t["P"] = t["P"] - K[:, :, None] * t["P"][:, 0, :][:, None, :]
            t["wh"], t["hits"], t["since"] = d[2:4], t["hits"] + 1, 0
            t["conf"] |= t["hits"] >= MIN_HITS
        hi, lo = D[D[:, 4] >= HI], D[(D[:, 4] < HI) & (D[:, 4] >= 0.1)]
        pairs, ut, ud = match(boxes, hi, IOU_MIN)
        for i, j in pairs:
            update(tracks[i], hi[j])
        if byte:                                       # second pass: leftover tracks x weak boxes
            p2, _, _ = match(boxes[ut], lo, IOU_MIN)
            for i, j in p2:
                update(tracks[ut[i]], lo[j])
        for j in ud:                                   # births from confident leftovers only
            tracks.append(dict(id=nxt, s=np.array([[hi[j, 0], 0.0], [hi[j, 1], 0.0]]), wh=hi[j, 2:4],
                               P=np.stack([np.diag([Rm, 1.0])] * 2), hits=1, since=0, conf=False))
            nxt += 1
        tracks = [t for t in tracks if (t["conf"] or t["since"] == 0) and t["since"] <= MAX_AGE]
        outs.append([(t["id"], np.r_[t["s"][:, 0], t["wh"]]) for t in tracks if t["conf"] and t["since"] == 0])
    return outs


def evaluate(gt, outs):
    last, fn, fp, sw, tp, pair_n, gt_n, tr_n, rows, tps = {}, 0, 0, 0, 0, {}, {}, {}, [], []
    for G, O in zip(gt, outs):
        ids = [o[0] for o in O]
        q = iou(G, np.array([o[1] for o in O]).reshape(-1, 4))
        m = {}                                         # keep last frame's pairs while they still overlap
        for g in range(len(G)):
            k = ids.index(last[g]) if last.get(g) in ids else -1
            if k >= 0 and k not in m.values() and q[g, k] >= 0.5:
                m[g] = k
        rest_g, rest_o = [g for g in range(len(G)) if g not in m], [k for k in range(len(O)) if k not in m.values()]
        if rest_g and rest_o:
            sub = q[np.ix_(rest_g, rest_o)]
            for a, b in zip(*linear_sum_assignment(np.where(sub >= 0.5, 1 - sub, 1e3))):
                if sub[a, b] >= 0.5:
                    m[rest_g[a]] = rest_o[b]
        row = {}
        for g in range(len(G)):
            gt_n[g] = gt_n.get(g, 0) + 1
            if g in m:
                tid = ids[m[g]]
                sw += g in last and last[g] != tid
                last[g], row[g] = tid, tid
                tp += 1
                pair_n[g, tid] = pair_n.get((g, tid), 0) + 1
                tps.append((g, tid))
            else:
                fn += 1
        for i in ids:
            tr_n[i] = tr_n.get(i, 0) + 1
        fp += len(O) - len(m)
        rows.append(row)
    ass = np.mean([pair_n[k] / (gt_n[k[0]] + tr_n[k[1]] - pair_n[k]) for k in tps])
    n_gt = sum(gt_n.values())
    return dict(mota=1 - (fn + fp + sw) / n_gt, hota=np.sqrt(tp / (tp + fn + fp) * ass), sw=sw, fn=fn, fp=fp, rows=rows)


gt, dets = simulate(np.random.default_rng(SEED))
res = {name: evaluate(gt, track(dets, byte)) for name, byte in (("SORT", False), ("ByteTrack", True))}

fig, axes = plt.subplots(2, 1, figsize=(10, 5), layout="constrained", sharex=True)
for ax, (name, r) in zip(axes, res.items()):
    for f, row in enumerate(r["rows"]):
        for g, tid in row.items():
            ax.barh(g, 1, left=f, height=0.64, color=f"C{(tid - 1) % 10}")
    ax.set(ylabel="object", yticks=range(NOBJ), yticklabels=list("ABCDEF"),
           title=f"{name}: which track ID covers each object (gaps = missed)")
    ax.grid(False)
axes[1].set_xlabel("frame")

for name, r in res.items():
    print(f"{name:9s}  MOTA {r['mota']:.1%}  HOTA(0.5) {r['hota']:.1%}  ID switches {r['sw']}  "
          f"missed {r['fn']}  false positives {r['fp']}")
plt.show()
