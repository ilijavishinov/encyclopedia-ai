"""Trains the three networks whose weights are stored inside ../index.html (patch sizes 2, 4 and 6).

    python train.py 2 26000     trains one network and saves weights2.pkl (patch 2 took about 22 minutes)
    python train.py export      writes the weights of all three networks into ../index.html
Only NumPy is needed. The page does not need this folder; it is kept so that the weights can be made again.
"""
import base64, json, os, pickle, re, sys, time
import numpy as np
from dit_core import DiT, train

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "weights{}.pkl")
NAMES = ["inp", "bias", "pos", "cls", "t1", "t2", "fmod", "fb", "out", "ob"]
NAMES += [f"{a}{b}" for b in range(3) for a in ("q", "o", "m1", "mb", "m2", "ad", "ab")]


def export():
    """Rounds every weight matrix to 8-bit integers with one scale and puts them into the page."""
    pack = {}
    for p in (2, 4, 6):
        weights, history = pickle.load(open(FILE.format(p), "rb"))
        scales, data = [], b""
        for name in NAMES:
            scale = float(abs(weights[name]).max() / 127)
            scales.append(float(f"{scale:.5g}"))
            data += np.round(weights[name] / scale).astype(np.int8).tobytes()
        pack[p] = {"s": scales, "w": base64.b64encode(data).decode()}
    page = os.path.join(HERE, "..", "index.html")
    text = open(page, encoding="utf-8").read()
    line = "const PACK = " + json.dumps(pack, separators=(",", ":")) + ";"
    text, count = re.subn(r"^const PACK = .*;$", lambda _: line, text, flags=re.M)
    assert count == 1, "the line with the weights was not found"
    open(page, "w", encoding="utf-8").write(text)


if sys.argv[1] == "export":
    export()
else:
    patch, steps = int(sys.argv[1]), int(sys.argv[2])
    net, start = DiT(patch), time.time()
    history = train(net, steps, np.random.default_rng(1), log=max(100, steps // 20))
    pickle.dump(({k: q.v for k, q in net.P.items()}, history), open(FILE.format(patch), "wb"))
    print(f"{time.time() - start:.0f} s")
