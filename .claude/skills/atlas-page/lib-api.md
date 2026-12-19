# `L` (assets/lib.js), `NN` (assets/nn.js), `Tree` (assets/tree.js) — quick reference

## Colours & theme
- `L.col(name)` → CSS colour: series `"s1".."s8"` (s1 blue, s2 orange, s3 green, s4 amber, s5 pink, s6 dark green, s7 purple, s8 red), `"neutral"` (light grey / dark grey in dark mode), `"ink"`, `"ink2"` (muted text), `"surface"` (canvas bg), `"grid"`, `"axis"`, `"accent"`.
- `L.series(i)` 0-based series colour. `L.rgba(hex, a)` → css string. `L.hex2rgb(hex)` → [r,g,b]. `L.mix(c1,c2,t)` rgb arrays.
- `L.seq(t)` sequential ramp t∈[0,1] → [r,g,b]; `L.div(t)` diverging t∈[−1,1] → [r,g,b]; `L.rgbStr([r,g,b], a)` → css.
- `L.classTint(probs, strength)` → background rgb for class probabilities (classes → s1, s2, s3, s7, s5).
- `L.isDark()`, `L.onTheme(fn)`. Plots redraw on theme change via `plot.ondraw = draw`.

## Math & stats
- `L.fmt(v, d=3)` pretty number: exponential only below 1e-3 or from 1e6, otherwise `toFixed(d)` — so `L.fmt(0.0012, 2)` prints "0" (use more digits or `toExponential` for small values); "–" for NaN, ∞ for infinities. `L.pct(v, d=1)`.
- `L.clamp, L.lerp, L.linspace(a,b,n), L.range(n), L.sum, L.mean, L.variance(a, ddof), L.std, L.argmax, L.argmin`. `L.range(n)` gives 0..n−1, `L.range(a, b)` gives a..b−1.
- `L.sigmoid, L.softmax(a, T=1), L.logsumexp, L.quantile(sorted, q), L.histogram(data, lo, hi, bins)` → `{counts, width, edges, centers}`.
- `L.dist2(a,b)` (2-D squared), `L.dot, L.norm`.
- Special functions: `L.lgamma, L.lbeta, L.lchoose, L.erf, L.gammaP(a,x)` (reg. lower incomplete gamma), `L.betaI(x,a,b)`.
- `L.normCdf(x,m,s)` and the upper tail `L.normSf(x,m,s)` are precise far into the tails (use normSf, not 1 − normCdf, for tiny p-values).
- Densities: `normPdf(x,m,s) normCdf normInv(p) binomPmf(k,n,p) poissonPmf(k,lam) betaPdf gammaPdf(x,k,theta) expPdf tPdf(x,nu) chi2Pdf fPdf lognormPdf laplacePdf cauchyPdf mvnPdf2(x,y,mu,S)`.
- CDFs/inverses: `tCdf, chi2Cdf, fCdf, tInv(p,nu), chi2Inv(p,k), L.invert(cdf, p, lo, hi)`; `L.integrate(f,a,b,n=200)` (Simpson).

## Randomness
`const R = L.Random(seed)`: `R.u()` uniform, `R.n(m=0, sd=1)`, `R.int(n)`, `R.choice(arr)`, `R.exp(lam)`, `R.gamma(k, theta)`,
`R.beta(a,b)`, `R.poisson(lam)`, `R.binom(n,p)`, `R.categorical(probs)`, `R.shuffle(arr)` (in place), `R.mvn2(mu, S)`.
`L.R` is an unseeded default — prefer seeded generators so pages are reproducible.

## Linear algebra (arrays of arrays)
`L.zeros(r,c), L.eye(n), L.T(A), L.matmul(A,B), L.matvec(A,v), L.solve(A,b)` (Gaussian elimination),
`L.cholesky(A, jitter)` → lower L, `L.cholSolve(Lm, b)`, `L.forwardSolve(Lm, b)`,
`L.eigSym(A)` → `{values, vectors}` (Jacobi; `vectors[i][k]` = component i of eigenvector k; values not guaranteed sorted),
`L.svd(A)` → `{U, S, V}`; `U` and `V` are lists of singular vectors (`U[k][i]` = component i of vector k), not matrices with vectors in columns.

## Toy datasets (`L.data`)
`blobs(n, k, R, spread)`, `moons(n, R, noise)`, `circles(n, R, noise)`, `xor(n, R, noise)`, `spiral(n, R, noise, k)` →
`{ X: [[x1, x2], …], y: [label, …] }`, roughly centred on 0 within about [−1, 1]² (blobs alternate labels 0..k−1).

## Plot (canvas)
```js
const P = new L.Plot("#c", { height: 260, xlim: [0, 1], ylim: [0, 1], pad: { l: 48, b: 28 }, equal: false, aspect: null });
P.ondraw = draw;                 // redraw on resize / theme change
P.setLimits([x0, x1], [y0, y1]); // change ranges
P.clear().axes({ xlabel, ylabel, xfmt, yfmt, xticks, yticks, grid: true, xAxisAt0, yAxisAt0 });
```
Drawing (all in data coordinates; options `{color, width, alpha, dash}` unless noted; all return the plot):
- `line(xs, ys, o)`, `polyline(pts, o)`, `fn(f, {from, to, n, ...})`
- `area(xs, ys, {base, alpha=0.25})`, `fnArea(f, a, b, o)`, `band(xs, lo, hi, {alpha=0.2})`
- `bars(xs, hs, width, {color, colors[], base})`, `rect(x0,y0,x1,y1, {color|fill, alpha=0.2, stroke, width})`
- `points(pts, {r=4, rs[], color, colors[], ring=true, stroke, alpha})`, `dot(x,y,o)`, `marker(x,y,{r})` (hollow ring), `cross(x,y,{size,color})`
- `vline(x,o)`, `hline(y,o)`, `arrow(x0,y0,x1,y1,{head=10,...})`
- `text(s, x, y, {size=12, weight, color, align, baseline, dx, dy, px:true for pixel coords, halo=true})`
- `ellipse(mu, S, nsig=2, o)` covariance ellipse
- `field(f(x,y) → [r,g,b(,a)], {res=4, smooth})` heat map over the plot area; `contour(f, levels, {step=6, color, width})`
- `matrix(M, colorFn(v,r,c) → rgb, [x0,y0,x1,y1], {smooth})` image of a matrix (row 0 at the top)
- `clip(true)` … `clip(false)`; coordinate helpers `X(x), Y(y)` (data→px), `ix(px), iy(py)` (px→data), `sx(d), sy(d)` lengths
- `interact({ down(x,y,e) → true to start drag, drag(x,y), up(x,y), click(x,y), move(x,y), leave() })`; `nearest(pts, x, y, maxPx)` → index or −1

## Controls, readouts, legend, animation
```js
const ui = L.controls("#ctl", {
  k:    { label: "neighbours k", min: 1, max: 25, step: 1, value: 5, fmt: (v) => v },   // slider (fmt optional)
  kind: { type: "select", label: "kernel", options: { rbf: "RBF", lin: "linear" }, value: "rbf" },
  show: { type: "check", label: "show boundary", value: true },
  txt:  { type: "text", label: "prompt", value: "…", hint: "…" },   // or type: "textarea", rows
  btns: { type: "buttons", items: [{ label: "▶ Train", primary: true, id: "play", onClick: () => {} }, { label: "Reset", onClick: () => { init(); draw(); } }] },
}, (key, v) => { /* on change */ draw(); });
ui.v.k; ui.els.play; ui.set("k", 7, /*fire*/ false);   // the change callback of ui.set runs asynchronously: in a probe, wait a moment before reading results
L.readout("#ro", { "test accuracy": L.pct(acc), step });       // tiles
L.legend("#leg", [{ label: "train", color: L.col("s1"), kind: "line" }]); // kind: box | line | dash | dot
const loop = L.loop((dt) => { stepN(); draw(); if (done) return false; });
L.playButton(ui.els.play, loop, ["▶ Train", "⏸ Pause"]);       // auto-clicked by smoke_test --autoplay
L.preview(ui.els.play, () => { while (step < MAX) trainStep(); }, init);   // right after the final init(): the page opens with a finished example
                                                                          // run, ▶ starts from the beginning; { also: [ui.els.one] } for a "one step" button;
                                                                          // slow runs: one step per call + return false at the end + { draw } = in the background
```
`L.tex(s, display)` renders KaTeX to an HTML string (for dynamic labels in HTML, not canvas).

## NN (include `libs: nn`)
`const net = new NN.Net([2, 16, 16, 1], ["tanh", "tanh", "sigmoid"], R)`; activations: tanh, relu, leaky, sigmoid, linear.
`net.forward(x)` → output array (stores activations); `net.backward(dLoss_dOutput)` accumulates grads and returns dLoss/dInput;
`net.step(lr, { opt: "adam"|"sgd", l2, clip })` averages accumulated grads over the backward calls, updates, zeroes.
Weights: `net.W[l][i][j]`, `net.b[l][i]`; `net.paramCount()`.

## Tree (include `libs: tree`)
`Tree.build(X, y, { maxDepth, minLeaf, criterion: "gini"|"entropy"|"mse", K, maxFeatures, rng })` → root node;
`Tree.predict(node, x)` → class-probability array (classification) or number (regression); `Tree.leaves(node)`,
`Tree.depth(node)`, `Tree.splits(node, box)` → split segments for drawing 2-D partitions.
