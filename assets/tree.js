/* CART decision/regression trees, shared by the tree, forest and boosting pages. */
(function () {
  "use strict";
  const T = (window.Tree = {});

  const gini = (c, n) => { let s = 1; for (const v of c) s -= (v / n) ** 2; return s; };
  const entropy = (c, n) => { let s = 0; for (const v of c) if (v) s -= (v / n) * Math.log2(v / n); return s; };

  /**
   * Build a tree.
   * X: array of feature vectors, y: labels (ints 0..K-1) or numbers (regression)
   * opts: { maxDepth, minLeaf, criterion: 'gini'|'entropy'|'mse', K, maxFeatures, rng }
   */
  T.build = function (X, y, opts = {}) {
    const o = Object.assign({ maxDepth: 4, minLeaf: 1, criterion: "gini", K: 2, maxFeatures: null, rng: Math.random }, opts);
    const D = X[0].length, reg = o.criterion === "mse";
    const leafValue = (idx) => {
      if (reg) { let s = 0; for (const i of idx) s += y[i]; return s / idx.length; }
      const c = new Array(o.K).fill(0); for (const i of idx) c[y[i]]++; return c.map((v) => v / idx.length);
    };
    const impurity = (idx) => {
      if (reg) { let m = 0; for (const i of idx) m += y[i]; m /= idx.length; let s = 0; for (const i of idx) s += (y[i] - m) ** 2; return s / idx.length; }
      const c = new Array(o.K).fill(0); for (const i of idx) c[y[i]]++;
      return o.criterion === "entropy" ? entropy(c, idx.length) : gini(c, idx.length);
    };
    let nodes = 0;
    function grow(idx, depth) {
      nodes++;
      const node = { n: idx.length, value: leafValue(idx), impurity: impurity(idx), depth, leaf: true };
      if (depth >= o.maxDepth || idx.length < 2 * o.minLeaf || node.impurity < 1e-12) return node;
      let feats = [...Array(D).keys()];
      if (o.maxFeatures && o.maxFeatures < D) {
        for (let i = feats.length - 1; i > 0; i--) { const j = Math.floor(o.rng() * (i + 1)); [feats[i], feats[j]] = [feats[j], feats[i]]; }
        feats = feats.slice(0, o.maxFeatures);
      }
      let best = null;
      for (const f of feats) {
        const s = idx.slice().sort((a, b) => X[a][f] - X[b][f]), n = s.length;
        if (reg) {
          let sl = 0, sl2 = 0, sr = 0, sr2 = 0;
          for (const i of s) { sr += y[i]; sr2 += y[i] * y[i]; }
          for (let k = 0; k < n - 1; k++) {
            const v = y[s[k]]; sl += v; sl2 += v * v; sr -= v; sr2 -= v * v;
            const nl = k + 1, nr = n - nl;
            if (nl < o.minLeaf || nr < o.minLeaf || X[s[k]][f] === X[s[k + 1]][f]) continue;
            const cost = (sl2 - (sl * sl) / nl) + (sr2 - (sr * sr) / nr);
            if (!best || cost < best.cost) best = { cost, f, thr: (X[s[k]][f] + X[s[k + 1]][f]) / 2, k, s };
          }
        } else {
          const cl = new Array(o.K).fill(0), cr = new Array(o.K).fill(0);
          for (const i of s) cr[y[i]]++;
          const imp = o.criterion === "entropy" ? entropy : gini;
          for (let k = 0; k < n - 1; k++) {
            cl[y[s[k]]]++; cr[y[s[k]]]--;
            const nl = k + 1, nr = n - nl;
            if (nl < o.minLeaf || nr < o.minLeaf || X[s[k]][f] === X[s[k + 1]][f]) continue;
            const cost = nl * imp(cl, nl) + nr * imp(cr, nr);
            if (!best || cost < best.cost - 1e-12) best = { cost, f, thr: (X[s[k]][f] + X[s[k + 1]][f]) / 2, k, s };
          }
        }
      }
      if (!best) return node;
      const gainOk = reg ? best.cost < node.impurity * idx.length - 1e-12 : best.cost < node.impurity * idx.length - 1e-12;
      if (!gainOk) return node;
      node.leaf = false; node.feat = best.f; node.thr = best.thr;
      node.left = grow(best.s.slice(0, best.k + 1), depth + 1);
      node.right = grow(best.s.slice(best.k + 1), depth + 1);
      return node;
    }
    const root = grow([...Array(X.length).keys()], 0);
    root.count = nodes;
    return root;
  };

  T.predict = function (node, x) {
    while (!node.leaf) node = x[node.feat] <= node.thr ? node.left : node.right;
    return node.value;
  };
  T.leaves = function (node) { return node.leaf ? 1 : T.leaves(node.left) + T.leaves(node.right); };
  T.depth = function (node) { return node.leaf ? 0 : 1 + Math.max(T.depth(node.left), T.depth(node.right)); };
  // collect split segments within a box for drawing: [{f, thr, lo:[x0,y0], hi:[x1,y1]}]
  T.splits = function (node, box, out = []) {
    if (node.leaf) return out;
    const [x0, y0, x1, y1] = box;
    if (node.feat === 0) { out.push([[node.thr, y0], [node.thr, y1], node.depth]); T.splits(node.left, [x0, y0, node.thr, y1], out); T.splits(node.right, [node.thr, y0, x1, y1], out); }
    else { out.push([[x0, node.thr], [x1, node.thr], node.depth]); T.splits(node.left, [x0, y0, x1, node.thr], out); T.splits(node.right, [x0, node.thr, x1, y1], out); }
    return out;
  };
})();
