/* A tiny fully-connected neural network with manual backprop and Adam.
 * Used by the MLP, autoencoder and GAN pages. Exposed as window.NN. */
(function () {
  "use strict";
  const ACT = {
    tanh: { f: Math.tanh, d: (y) => 1 - y * y },
    relu: { f: (x) => (x > 0 ? x : 0), d: (y) => (y > 0 ? 1 : 0) },
    leaky: { f: (x) => (x > 0 ? x : 0.1 * x), d: (y) => (y > 0 ? 1 : 0.1) },
    sigmoid: { f: (x) => 1 / (1 + Math.exp(-x)), d: (y) => y * (1 - y) },
    linear: { f: (x) => x, d: () => 1 },
  };
  class Net {
    // sizes: [in, h1, ..., out]; acts: activation per layer (length sizes.length-1)
    constructor(sizes, acts, R = L.R, initScale = 1) {
      this.sizes = sizes; this.acts = acts; this.t = 0;
      this.W = []; this.b = [];
      for (let l = 0; l < sizes.length - 1; l++) {
        const fanIn = sizes[l], s = initScale * (acts[l] === "relu" || acts[l] === "leaky" ? Math.sqrt(2 / fanIn) : Math.sqrt(1 / fanIn));
        this.W.push(L.range(sizes[l + 1]).map(() => L.range(fanIn).map(() => R.n(0, s))));
        this.b.push(new Array(sizes[l + 1]).fill(0));
      }
      this.zero();
      this.mW = this.W.map((M) => M.map((r) => r.map(() => 0))); this.vW = this.W.map((M) => M.map((r) => r.map(() => 0)));
      this.mb = this.b.map((v) => v.map(() => 0)); this.vb = this.b.map((v) => v.map(() => 0));
    }
    zero() { this.gW = this.W.map((M) => M.map((r) => r.map(() => 0))); this.gb = this.b.map((v) => v.map(() => 0)); this.count = 0; }
    forward(x) {
      const A = [x];
      for (let l = 0; l < this.W.length; l++) {
        const a = A[l], W = this.W[l], b = this.b[l], f = ACT[this.acts[l]].f, out = new Array(W.length);
        for (let i = 0; i < W.length; i++) { let s = b[i]; const w = W[i]; for (let j = 0; j < a.length; j++) s += w[j] * a[j]; out[i] = f(s); }
        A.push(out);
      }
      this.A = A;
      return A[A.length - 1];
    }
    // dOut: dLoss/dOutput (post-activation). Accumulates gradients; returns dLoss/dInput.
    backward(dOut, accumulate = true) {
      let d = dOut.slice();
      for (let l = this.W.length - 1; l >= 0; l--) {
        const a = this.A[l], y = this.A[l + 1], W = this.W[l], dact = ACT[this.acts[l]].d;
        const dz = d.map((v, i) => v * dact(y[i]));
        const dIn = new Array(a.length).fill(0);
        for (let i = 0; i < W.length; i++) {
          const w = W[i], gz = dz[i];
          if (accumulate) { const g = this.gW[l][i]; for (let j = 0; j < a.length; j++) g[j] += gz * a[j]; this.gb[l][i] += gz; }
          for (let j = 0; j < a.length; j++) dIn[j] += w[j] * gz;
        }
        d = dIn;
      }
      if (accumulate) this.count++;
      return d;
    }
    step(lr, o = {}) {
      const { opt = "adam", l2 = 0, b1 = 0.9, b2 = 0.999, clip = 5 } = o, n = Math.max(1, this.count);
      this.t++;
      const upd = (P, G, Mo, Vo) => {
        for (let i = 0; i < P.length; i++) {
          let g = G[i] / n + l2 * P[i];
          g = Math.max(-clip, Math.min(clip, g));
          if (opt === "adam") {
            Mo[i] = b1 * Mo[i] + (1 - b1) * g; Vo[i] = b2 * Vo[i] + (1 - b2) * g * g;
            const mh = Mo[i] / (1 - Math.pow(b1, this.t)), vh = Vo[i] / (1 - Math.pow(b2, this.t));
            P[i] -= (lr * mh) / (Math.sqrt(vh) + 1e-8);
          } else P[i] -= lr * g;
        }
      };
      for (let l = 0; l < this.W.length; l++) {
        for (let i = 0; i < this.W[l].length; i++) upd(this.W[l][i], this.gW[l][i], this.mW[l][i], this.vW[l][i]);
        upd(this.b[l], this.gb[l], this.mb[l], this.vb[l]);
      }
      this.zero();
    }
    paramCount() { return L.sum(this.W.map((M, l) => M.length * M[0].length + this.b[l].length)); }
  }
  window.NN = { Net, ACT };
})();
