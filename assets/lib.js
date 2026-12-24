/* Shared library for every topic page: page chrome, theming, canvas plotting,
 * controls, random numbers, distributions, linear algebra and toy datasets.
 * Exposed as the global `L`. No dependencies. */
(function () {
  "use strict";
  const L = (window.L = {});

  // ======================================================================
  // Theme & colours
  // ======================================================================
  let colorCache = null;
  L.col = function (name) {
    if (!colorCache) colorCache = {};
    if (!(name in colorCache)) {
      colorCache[name] = getComputedStyle(document.documentElement).getPropertyValue("--" + name).trim() || "#888";
    }
    return colorCache[name];
  };
  L.series = (i) => L.col("s" + ((i % 8) + 1)); // 0-based
  L.hex2rgb = function (hex) {
    hex = hex.replace("#", "");
    if (hex.length === 3) hex = hex.split("").map((c) => c + c).join("");
    const n = parseInt(hex, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  };
  L.rgba = (hex, a) => { const [r, g, b] = L.hex2rgb(hex); return `rgba(${r},${g},${b},${a})`; };
  L.mix = (c1, c2, t) => c1.map((v, i) => v + (c2[i] - v) * t);
  L.isDark = () => document.documentElement.dataset.theme === "dark" ||
    (!document.documentElement.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
  L.isGray = () => document.documentElement.dataset.theme === "gray";
  // sequential blue ramp (t in [0,1]) light -> dark; in dark mode, dark -> light
  const SEQ = ["#f3f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
  const SEQ_G = ["#a5adb8", "#93b0d0", "#7aa8db", "#559add", ...SEQ.slice(4)]; // gray theme: the low end is as dim as the panel
  const SEQ_D = ["#1c1f24", "#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"];
  L.seq = function (t) {
    const ramp = (L.isDark() ? SEQ_D : L.isGray() ? SEQ_G : SEQ).map(L.hex2rgb);
    t = Math.max(0, Math.min(1, t)) * (ramp.length - 1);
    const i = Math.min(ramp.length - 2, Math.floor(t));
    return L.mix(ramp[i], ramp[i + 1], t - i);
  };
  // diverging blue <-> grey <-> red, t in [-1,1]
  L.div = function (t) {
    t = Math.max(-1, Math.min(1, t));
    const mid = L.hex2rgb(L.col("neutral"));
    const end = L.hex2rgb(t < 0 ? (L.isDark() ? "#338ced" : "#2370cd") : (L.isDark() ? "#eb6263" : "#dc3c3d"));
    return L.mix(mid, end, Math.abs(t));
  };
  // background colour for a vector of class probabilities (classes 0..2 -> series 1..3)
  L.classTint = function (probs, strength = 0.55) {
    const cols = [L.col("s1"), L.col("s2"), L.col("s3"), L.col("s7"), L.col("s5")].map(L.hex2rgb), bg = L.hex2rgb(L.col("surface"));
    const K = probs.length, mixc = [0, 0, 0];
    probs.forEach((p, k) => { for (let c = 0; c < 3; c++) mixc[c] += p * cols[k][c]; });
    const conf = K > 1 ? (Math.max(...probs) - 1 / K) / (1 - 1 / K) : 1;
    return L.mix(bg, mixc, 0.12 + strength * conf);
  };
  L.rgbStr = (c, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;

  const themeListeners = [];
  L.onTheme = (fn) => themeListeners.push(fn);
  function applyTheme(mode) {
    if (mode === "auto") delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = mode;
    colorCache = null;
    themeListeners.forEach((f) => f());
    L._plots.forEach((p) => p.redraw());
  }
  L.setTheme = (mode) => { localStorage.setItem("iml-theme", mode); applyTheme(mode); };
  (function initTheme() {
    const m = localStorage.getItem("iml-theme");
    if (m && m !== "auto") document.documentElement.dataset.theme = m;
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => applyTheme(localStorage.getItem("iml-theme") || "auto"));
  })();

  // ======================================================================
  // Names of researchers: <r-n n="Geoffrey Hinton">a researcher</r-n> (written by tools/names.py).
  // Hovering, focusing or tapping shows the name; the "Names" button shows all of them.
  // ======================================================================
  L.namesOn = () => localStorage.getItem("iml-names") === "show";
  L.plainNames = (s) => String(s).replace(/<r-n n=(["'])(.*?)\1>[^<]*<\/r-n>/g, "$2").replace(/&#39;/g, "'"); // text with the real names, for searching
  function drawName(el) {
    const on = L.namesOn();
    if (!on && el.dataset.label === undefined) return;
    if (el.dataset.label === undefined) el.dataset.label = el.textContent;
    el.textContent = on ? el.getAttribute("n") : el.dataset.label;
  }
  L.setNames = (on) => {
    localStorage.setItem("iml-names", on ? "show" : "hide");
    document.documentElement.classList.toggle("names-on", on);
    document.querySelectorAll("r-n").forEach(drawName);
    nameTip();
  };
  document.documentElement.classList.toggle("names-on", L.namesOn());
  if (window.customElements && !customElements.get("r-n")) customElements.define("r-n", class extends HTMLElement {
    connectedCallback() { this.tabIndex = L.namesOn() ? -1 : 0; if (document.readyState !== "loading") drawName(this); } // while the page loads the text is not there yet
  });
  // puts a tooltip under (or above) an element
  function placeTip(tip, el) {
    tip.style.display = "block";
    const r = [...el.getClientRects()][0] || el.getBoundingClientRect(), tw = tip.offsetWidth, th = tip.offsetHeight;
    const x = Math.max(8 + window.scrollX, Math.min(r.left + window.scrollX + r.width / 2 - tw / 2, window.scrollX + document.documentElement.clientWidth - tw - 8));
    let y = r.bottom + window.scrollY + 6; if (r.bottom + th + 12 > window.innerHeight) y = r.top + window.scrollY - th - 6;
    tip.style.left = x + "px"; tip.style.top = y + "px";
  }
  let rtip = null, rtipHide = null;
  function paperOf(el) { // in a reference list or under the title: the linked paper that follows the name
    if (!el.closest(".refs, .topic-head .paper")) return null;
    for (let n = el.nextSibling; n; n = n.nextSibling) {
      if (n.nodeType === 1 && n.matches("r-n")) return null;
      if (n.nodeType === 1 && n.matches("a.paper")) return n;
      if (n.nodeType === 3 && n.textContent.includes(";")) return null;
    }
    return null;
  }
  function nameTip(el) {
    clearTimeout(rtipHide);
    if (!el || L.namesOn()) { if (rtip) rtip.style.display = "none"; return; }
    if (!rtip) { rtip = document.createElement("div"); rtip.id = "rtip"; rtip.setAttribute("role", "tooltip"); document.body.appendChild(rtip);
      rtip.addEventListener("mouseover", () => clearTimeout(rtipHide)); rtip.addEventListener("mouseout", () => { rtipHide = setTimeout(nameTip, 250); }); }
    rtip.textContent = el.getAttribute("n");
    const a = paperOf(el);
    rtip.classList.toggle("has-link", !!a);
    if (a) { const l = document.createElement("a"); l.href = a.href; l.target = "_blank"; l.rel = "noopener"; l.textContent = "Open the paper ↗"; rtip.append(document.createElement("br"), l); }
    placeTip(rtip, el);
  }
  const nameAt = (ev) => (ev.target.closest ? ev.target.closest("r-n") : null);
  ["mouseover", "focusin", "click"].forEach((k) => document.addEventListener(k, (ev) => { const el = nameAt(ev); if (el) nameTip(el); else if (k === "click" && !(ev.target.closest && ev.target.closest("#rtip"))) nameTip(); }));
  ["mouseout", "focusout"].forEach((k) => document.addEventListener(k, (ev) => { if (nameAt(ev)) { clearTimeout(rtipHide); rtipHide = setTimeout(nameTip, rtip && rtip.classList.contains("has-link") ? 250 : 0); } }));
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") nameTip(); });
  document.addEventListener("DOMContentLoaded", () => { if (L.namesOn()) document.querySelectorAll("r-n").forEach(drawName); });

  // ======================================================================
  // Page chrome: top bar, title block, prev/next, KaTeX
  // ======================================================================
  // Where things are: L.root = the site folder, L.url(slug) = the page of a topic (topics/<area folder>/<slug>/index.html)
  const libSrc = document.currentScript && document.currentScript.src;
  L.root = libSrc ? libSrc.replace(/assets\/lib\.js(\?.*)?$/, "") : "";
  let catOf = null;
  L.dir = (slug) => { catOf = catOf || new Map((window.TOPICS || []).map((t) => [t.slug, t.cat])); return `topics/${CATS[catOf.get(slug)].dir}/${slug}/`; };
  L.url = (slug) => L.root + L.dir(slug) + "index.html";

  L.page = function () {
    const slug = document.body.dataset.topic;
    const root = L.root;
    const T = window.TOPICS || [];
    const idx = T.findIndex((t) => t.slug === slug);
    const topic = T[idx];

    const bar = document.createElement("header");
    bar.className = "topbar";
    const themeIcon = () => ("Theme: " + (document.documentElement.dataset.theme || "auto"));
    const namesText = () => "Names: " + (L.namesOn() ? "shown" : "hidden");
    bar.innerHTML = `<a class="brand" href="${root}index.html">Interactive <span>ML</span> Atlas</a>
      <span class="crumb">${topic ? "› " + CATS[topic.cat].name + " › " + topic.title : ""}</span>
      <span class="spacer"></span>
      <a class="navbtn" href="${root}checklist.html" title="Pick the topics you want built next">Wishlist</a><a class="navbtn" href="${root}glossary.html" title="All technical terms with definitions">Glossary</a>
      ${topic && idx > 0 ? `<a class="navbtn" href="${L.url(T[idx - 1].slug)}" title="${T[idx - 1].title}">← Prev</a>` : ""}
      ${topic && idx < T.length - 1 ? `<a class="navbtn" href="${L.url(T[idx + 1].slug)}" title="${T[idx + 1].title}">Next →</a>` : ""}
      <button id="namesBtn" title="Show or hide the names of researchers. While they are hidden, point at “a researcher” to see who it is.">${namesText()}</button>
      <button id="themeBtn" title="Switch theme: auto, light, gray, dark">${themeIcon()}</button>`;
    document.body.prepend(bar);
    bar.querySelector("#namesBtn").onclick = (e) => { L.setNames(!L.namesOn()); e.target.textContent = namesText(); };
    bar.querySelector("#themeBtn").onclick = (e) => {
      const order = ["auto", "light", "gray", "dark"];
      const cur = localStorage.getItem("iml-theme") || "auto";
      L.setTheme(order[(order.indexOf(cur) + 1) % order.length]);
      e.target.textContent = themeIcon();
    };

    if (topic) {
      document.title = topic.title + " · Interactive ML Atlas";
      const head = document.createElement("div");
      head.className = "topic-head";
      head.innerHTML = `<div class="meta"><span class="chip year">${topic.year}</span>
        <span class="chip">${CATS[topic.cat].name}</span><span>#${idx + 1} of ${T.length}</span></div>
        <h1>${topic.title}</h1><div class="paper">${topic.who} — ${topic.paperUrl ? `<a class="paper" href="${topic.paperUrl}" target="_blank" rel="noopener">${topic.paper}</a>` : topic.paper}</div>`;
      bar.after(head);
      const pager = document.createElement("nav");
      pager.className = "pager";
      if (idx > 0) pager.innerHTML += `<a class="prev" href="${L.url(T[idx - 1].slug)}"><div class="dir">← Previous</div>${T[idx - 1].title}</a>`;
      if (idx < T.length - 1) pager.innerHTML += `<a class="next" href="${L.url(T[idx + 1].slug)}"><div class="dir">Next →</div>${T[idx + 1].title}</a>`;
      document.body.appendChild(pager);
    }
    const local = document.createElement("script"); local.src = root + "assets/local.js"; document.head.appendChild(local); // empty here: a place for additions kept on one computer
    document.addEventListener("keydown", (e) => {
      if (!topic || e.target.closest("input,textarea,select")) return;
      if (e.key === "ArrowLeft" && e.altKey && idx > 0) location.href = L.url(T[idx - 1].slug);
      if (e.key === "ArrowRight" && e.altKey && idx < T.length - 1) location.href = L.url(T[idx + 1].slug);
    });
  };

  L.renderMath = function (el) {
    if (!window.renderMathInElement) return;
    renderMathInElement(el || document.body, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "\\[", right: "\\]", display: true },
        { left: "$", right: "$", display: false },
        { left: "\\(", right: "\\)", display: false },
      ],
      throwOnError: false,
    });
  };
  // KaTeX string -> HTML (for dynamic readouts)
  // (KaTeX loads deferred, so strings rendered before it is ready are upgraded on DOMContentLoaded)
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
  L.tex = (s, display) => (window.katex ? katex.renderToString(s, { throwOnError: false, displayMode: !!display })
    : `<span class="tex-pending" data-tex="${esc(s)}" data-display="${display ? 1 : 0}">${esc(s)}</span>`);

  // ======================================================================
  // Glossary: hoverable definitions for technical terms (assets/glossary.js)
  // ======================================================================
  let domReady = false, glossReady = false, glossDone = false;
  if (libSrc && !window.GLOSSARY) {
    const gs = document.createElement("script");
    gs.src = libSrc.replace(/lib\.js(\?.*)?$/, "glossary.js");
    gs.onload = () => { glossReady = true; if (domReady) L.linkTerms(); };
    document.head.appendChild(gs);
  } else glossReady = !!window.GLOSSARY;

  // ======================================================================
  // Python companion (<slug>.py next to the page, published by tools/build_python.py as python.js + figure.webp)
  // ======================================================================
  if (libSrc) {
    const ps = document.createElement("script");
    ps.src = libSrc.replace(/lib\.js(\?.*)?$/, "python.js"); // list of the pages that have one
    ps.onload = () => {
      const go = () => {
        const slug = document.body.dataset.topic;
        if (!slug || !(window.PYTHON || []).includes(slug)) return;
        const s = document.createElement("script"); s.src = "python.js"; document.head.appendChild(s);
      };
      if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", go); else go();
    };
    document.head.appendChild(ps);
  }
  L.python = function ({ slug, code, out }) { // called by the page's python.js
    const sec = document.createElement("section");
    sec.className = "py"; sec.id = "python";
    sec.innerHTML = `<h2>The same graphics in Python</h2>
      <p>A standalone script that computes this page's figure with NumPy and Matplotlib. The knobs are the variables at the top: change one and run it again. Random draws differ from the live lab, so noisy numbers will not match digit for digit.</p>
      <div class="py-grid"><div class="py-code"><div class="py-bar"><span>${slug}.py</span><span class="spacer"></span><button class="btn" type="button">Copy</button><a class="btn" href="${slug}.py" download>Download</a></div><pre></pre></div>
      <div class="py-out"><img loading="lazy" alt="Figure drawn by ${slug}.py" src="figure.webp"><div class="cap">Figure drawn by this script</div><pre class="mono-out"></pre>
      <div class="cap">Run it from the project folder: <code>pip install -r requirements.txt</code> once, then <code>python ${L.dir(slug)}${slug}.py</code></div></div></div>`;
    const pre = sec.querySelector(".py-code pre"), btn = sec.querySelector("button");
    pre.innerHTML = code; sec.querySelector(".mono-out").textContent = out;
    const source = () => { const c = pre.cloneNode(true); c.querySelectorAll("r-n").forEach((el) => (el.textContent = el.getAttribute("n"))); return c.textContent; }; // the script as in the file, with all names
    btn.onclick = () => {
      const done = (t) => { btn.textContent = t; setTimeout(() => (btn.textContent = "Copy"), 1500); };
      const select = () => { getSelection().selectAllChildren(pre); done("Selected: press Ctrl+C"); };
      if (navigator.clipboard) navigator.clipboard.writeText(source()).then(() => done("Copied"), select); else select();
    };
    const layout = document.querySelector(".layout"), meta = document.querySelector(".topic-head .meta");
    if (layout) layout.after(sec);
    if (meta) meta.insertAdjacentHTML("beforeend", '<a class="chip" href="#python">Python code ↓</a>');
  };

  L.linkTerms = function (root) {
    if (glossDone && !root) return;
    const G = window.GLOSSARY;
    if (!G || !G.length) return;
    glossDone = true;
    const here = document.body.dataset.topic;
    const byVariant = new Map();
    // terms this page uses in another sense: <body data-noterms="rank, margin"> (any name of the entry)
    const off = new Set((document.body.dataset.noterms || "").split(",").map((v) => v.trim().toLowerCase()).filter(Boolean));
    G.forEach((e, id) => e.names.some((n) => off.has(n.toLowerCase())) || e.names.forEach((n) => {
      const acr = /^[A-Z0-9][A-Z0-9\-²]*s?$/.test(n) && n.length <= 8;
      const vs = acr ? [n] : [n, n + "s", n.endsWith("y") ? n.slice(0, -1) + "ies" : null, /(s|x|ch|sh)$/.test(n) ? n + "es" : null];
      const cs = acr || /^[^\s\-]+[A-Z][^\s\-]*$/.test(n); // acronyms and one-word names like DoG, ReAct, ComplEx: exact spelling only, or every "dog" is a term
      vs.filter(Boolean).forEach((v) => { const k = v.toLowerCase(); if (!byVariant.has(k)) byVariant.set(k, []); byVariant.get(k).push({ id, cs, exact: v }); });
    }));
    const alts = [...byVariant.keys()].sort((a, b) => b.length - a.length).map((v) => v.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    const re = new RegExp("(?<![\\w\\-])(" + alts.join("|") + ")(?![\\w\\-])", "gi");
    const SKIP = "r-n,h1,h2,h3,h4,a,code,pre,.katex,.refs,.term,button,script,style,input,textarea,select,label,.legend,.readout,.mono-out,canvas";
    const BLOCK = "p,li,td,th,dd,dt,.fx,.cap,div";
    const roots = root ? [root] : document.querySelectorAll(".lesson");
    roots.forEach((r) => {
      const seenPerBlock = new WeakMap();
      const walker = document.createTreeWalker(r, NodeFilter.SHOW_TEXT, { acceptNode: (n) => (n.nodeValue.trim() && !(n.parentElement && n.parentElement.closest(SKIP)) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT) });
      const nodes = []; while (walker.nextNode()) nodes.push(walker.currentNode);
      nodes.forEach((node) => {
        const block = node.parentElement.closest(BLOCK) || r;
        let seen = seenPerBlock.get(block); if (!seen) { seen = new Set(); seenPerBlock.set(block, seen); }
        const text = node.nodeValue; let last = 0, m, frag = null; re.lastIndex = 0;
        while ((m = re.exec(text))) {
          const hits = byVariant.get(m[1].toLowerCase()) || [], hit = hits.find((h) => h.cs && m[1] === h.exact) || hits.find((h) => !h.cs);
          if (!hit || seen.has(hit.id)) continue;
          seen.add(hit.id);
          frag = frag || document.createDocumentFragment();
          frag.appendChild(document.createTextNode(text.slice(last, m.index)));
          const sp = document.createElement("span"); sp.className = "term"; sp.dataset.g = hit.id; sp.textContent = m[1];
          if (G[hit.id].slug === here) sp.classList.add("self");
          frag.appendChild(sp); last = m.index + m[1].length;
        }
        if (frag) { frag.appendChild(document.createTextNode(text.slice(last))); node.replaceWith(frag); }
      });
    });
    // one shared tooltip
    let tip = document.getElementById("gtip"), hideT = null, showT = null;
    if (!tip) { tip = document.createElement("div"); tip.id = "gtip"; tip.setAttribute("role", "tooltip"); document.body.appendChild(tip); }
    const show = (el) => {
      const e = G[+el.dataset.g], T = window.TOPICS || [], t = T.find((x) => x.slug === e.slug);
      tip.innerHTML = `<div class="gt-term">${e.names[0]}</div><div class="gt-def">${e.def}</div>` +
        (t && e.slug !== here ? `<a class="gt-link" href="${L.url(e.slug)}">Open page: ${t.title} →</a>` : t ? `<div class="gt-here">This page is about it.</div>` : "");
      placeTip(tip, el);
    };
    const hide = () => { tip.style.display = "none"; };
    if (!L._gtipBound) {
      L._gtipBound = true;
      document.addEventListener("mouseover", (ev) => {
        const t = ev.target.closest && ev.target.closest(".term");
        if (t) { clearTimeout(hideT); clearTimeout(showT); showT = setTimeout(() => show(t), 90); }
        else if (ev.target.closest && ev.target.closest("#gtip")) clearTimeout(hideT);
      });
      document.addEventListener("mouseout", (ev) => {
        if (ev.target.closest && (ev.target.closest(".term") || ev.target.closest("#gtip"))) { clearTimeout(showT); hideT = setTimeout(hide, 220); }
      });
      document.addEventListener("click", (ev) => {
        const t = ev.target.closest && ev.target.closest(".term");
        if (t) { show(t); ev.stopPropagation(); } else if (!(ev.target.closest && ev.target.closest("#gtip"))) hide();
      });
      document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") hide(); });
    }
  };

  document.addEventListener("DOMContentLoaded", () => {
    if (document.body.dataset.topic || document.body.dataset.home || document.body.dataset.root) L.page();
    if (document.body.dataset.topic) L.tryReset();
    document.querySelectorAll(".lesson, .lab").forEach((el) => L.renderMath(el));
    document.querySelectorAll(".tex-pending").forEach((el) => { el.outerHTML = L.tex(el.dataset.tex, el.dataset.display === "1"); });
    domReady = true;
    if (glossReady || window.GLOSSARY) L.linkTerms();
  });

  // "Try this" steps build on each other. The reset button reloads the page (labs keep no settings,
  // so a reload is exactly the start state) and comes back to the same scroll position.
  L.tryReset = function () {
    const key = "iml-reset-y", topic = document.body.dataset.topic, saved = sessionStorage.getItem(key);
    if (saved && saved.startsWith(topic + "|")) { sessionStorage.removeItem(key); const y = +saved.split("|")[1]; window.addEventListener("load", () => setTimeout(() => window.scrollTo(0, y), 60)); }
    document.querySelectorAll(".callout.try").forEach((box) => {
      const b = document.createElement("button"); b.className = "btn try-reset"; b.type = "button"; b.textContent = "↺ Back to start";
      b.title = "Put every control of the lab back to its starting value";
      b.addEventListener("click", () => { sessionStorage.setItem(key, topic + "|" + Math.round(window.scrollY)); location.reload(); });
      const note = document.createElement("div"); note.className = "try-note";
      note.textContent = "The steps build on each other. If you jump around or see other numbers, press ↺ to start the lab fresh.";
      const head = box.querySelector("b"); if (head) { head.before(b); head.after(note); } else box.prepend(b, note);
    });
  };

  // ======================================================================
  // Number formatting & small math helpers
  // ======================================================================
  L.fmt = function (v, d = 3) {
    if (v === undefined || v === null || Number.isNaN(v)) return "–";
    if (!isFinite(v)) return v > 0 ? "∞" : "−∞";
    const a = Math.abs(v);
    if (a !== 0 && (a < 1e-3 || a >= 1e6)) return v.toExponential(2).replace("e", "e");
    return (+v.toFixed(d)).toString().replace("-", "−");
  };
  L.pct = (v, d = 1) => (100 * v).toFixed(d) + "%";
  L.clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  L.lerp = (a, b, t) => a + (b - a) * t;
  L.linspace = (a, b, n) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1));
  L.range = (a, b) => b === undefined ? Array.from({ length: a }, (_, i) => i) : Array.from({ length: Math.max(0, b - a) }, (_, i) => a + i); // range(n) = 0..n-1, range(a, b) = a..b-1
  L.sum = (a) => a.reduce((s, v) => s + v, 0);
  L.mean = (a) => L.sum(a) / a.length;
  L.variance = (a, ddof = 0) => { const m = L.mean(a); return a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - ddof); };
  L.std = (a, ddof = 0) => Math.sqrt(L.variance(a, ddof));
  L.argmax = (a) => a.reduce((bi, v, i) => (v > a[bi] ? i : bi), 0);
  L.argmin = (a) => a.reduce((bi, v, i) => (v < a[bi] ? i : bi), 0);
  L.sigmoid = (z) => 1 / (1 + Math.exp(-z));
  L.softmax = function (a, T = 1) {
    const m = Math.max(...a.map((v) => v / T));
    const e = a.map((v) => Math.exp(v / T - m));
    const s = L.sum(e);
    return e.map((v) => v / s);
  };
  L.logsumexp = (a) => { const m = Math.max(...a); return m + Math.log(L.sum(a.map((v) => Math.exp(v - m)))); };
  L.quantile = function (sorted, q) {
    const p = (sorted.length - 1) * q, lo = Math.floor(p), hi = Math.ceil(p);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (p - lo);
  };
  L.histogram = function (data, lo, hi, bins) {
    const c = new Array(bins).fill(0), w = (hi - lo) / bins;
    for (const v of data) { const i = Math.floor((v - lo) / w); if (i >= 0 && i < bins) c[i]++; else if (v === hi) c[bins - 1]++; }
    return { counts: c, width: w, edges: L.range(bins + 1).map((i) => lo + i * w), centers: L.range(bins).map((i) => lo + (i + 0.5) * w) };
  };
  L.dist2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
  L.dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  L.norm = (a) => Math.sqrt(L.dot(a, a));

  // ======================================================================
  // Special functions & distributions
  // ======================================================================
  const LG = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  L.lgamma = function lgamma(x) {
    if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
    x -= 1;
    let a = LG[0];
    const t = x + 7.5;
    for (let i = 1; i < 9; i++) a += LG[i] / (x + i);
    return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
  };
  L.lbeta = (a, b) => L.lgamma(a) + L.lgamma(b) - L.lgamma(a + b);
  L.lchoose = (n, k) => L.lgamma(n + 1) - L.lgamma(k + 1) - L.lgamma(n - k + 1);
  // lower tail of the standard normal (Hart 1968 / West 2005), accurate to about 1e-15 and also far out in the tail
  const normTail = (z) => { // P(Z < -z) for z >= 0
    if (z > 37) return 0;
    const e = Math.exp(-0.5 * z * z);
    if (z > 7.07106781186547) return e / (z + 1 / (z + 2 / (z + 3 / (z + 4 / (z + 0.65))))) / 2.506628274631;
    const a = (((((0.0352624965998911 * z + 0.700383064443688) * z + 6.37396220353165) * z + 33.912866078383) * z + 112.079291497871) * z + 221.213596169931) * z + 220.206867912376;
    const b = ((((((0.0883883476483184 * z + 1.75566716318264) * z + 16.064177579207) * z + 86.7807322029461) * z + 296.564248779674) * z + 637.333633378831) * z + 793.826512519948) * z + 440.413735824752;
    return (e * a) / b;
  };
  L.erf = (x) => x === 0 ? 0 : Math.sign(x) * (1 - 2 * normTail(Math.abs(x) * Math.SQRT2));
  L.normPdf = (x, m = 0, s = 1) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
  L.normCdf = (x, m = 0, s = 1) => { const z = (x - m) / s; return z < 0 ? normTail(-z) : 1 - normTail(z); };
  L.normSf = (x, m = 0, s = 1) => L.normCdf(2 * m - x, m, s); // upper tail P(X > x); precise where 1 - normCdf(x) would round to 0
  L.normInv = function (p) { // Acklam
    const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239];
    const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572];
    const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
    const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
    if (p <= 0) return -Infinity; if (p >= 1) return Infinity;
    const pl = 0.02425;
    let q, r;
    if (p < pl) { q = Math.sqrt(-2 * Math.log(p)); return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    if (p > 1 - pl) { q = Math.sqrt(-2 * Math.log(1 - p)); return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    q = p - 0.5; r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  };
  L.binomPmf = (k, n, p) => (k < 0 || k > n ? 0 : Math.exp(L.lchoose(n, k) + (k ? k * Math.log(p) : 0) + (n - k ? (n - k) * Math.log(1 - p) : 0)));
  L.poissonPmf = (k, lam) => (k < 0 ? 0 : Math.exp(k * Math.log(lam) - lam - L.lgamma(k + 1)));
  L.betaPdf = (x, a, b) => (x <= 0 || x >= 1 ? 0 : Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - L.lbeta(a, b)));
  L.gammaPdf = (x, k, theta) => (x <= 0 ? 0 : Math.exp((k - 1) * Math.log(x) - x / theta - L.lgamma(k) - k * Math.log(theta)));
  L.expPdf = (x, lam) => (x < 0 ? 0 : lam * Math.exp(-lam * x));
  L.tPdf = (x, nu) => Math.exp(L.lgamma((nu + 1) / 2) - L.lgamma(nu / 2) - 0.5 * Math.log(nu * Math.PI) - ((nu + 1) / 2) * Math.log(1 + (x * x) / nu));
  L.chi2Pdf = (x, k) => L.gammaPdf(x, k / 2, 2);
  // incomplete gamma / beta (Numerical Recipes style) → CDFs of chi², t and F, plus inverses by bisection
  L.gammaP = function (a, x) { // regularized lower incomplete gamma P(a, x)
    if (x <= 0) return 0;
    const gln = L.lgamma(a);
    if (x < a + 1) { let ap = a, sum = 1 / a, del = sum; for (let n = 0; n < 500; n++) { ap++; del *= x / ap; sum += del; if (Math.abs(del) < Math.abs(sum) * 1e-14) break; } return sum * Math.exp(-x + a * Math.log(x) - gln); }
    let b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
    for (let i = 1; i < 500; i++) { const an = -i * (i - a); b += 2; d = an * d + b; if (Math.abs(d) < 1e-300) d = 1e-300; c = b + an / c; if (Math.abs(c) < 1e-300) c = 1e-300; d = 1 / d; const del = d * c; h *= del; if (Math.abs(del - 1) < 1e-14) break; }
    return 1 - Math.exp(-x + a * Math.log(x) - gln) * h;
  };
  L.betaI = function (x, a, b) { // regularized incomplete beta I_x(a, b)
    if (x <= 0) return 0; if (x >= 1) return 1;
    const bt = Math.exp(a * Math.log(x) + b * Math.log(1 - x) - L.lbeta(a, b));
    const cf = (x, a, b) => {
      let c = 1, d = 1 - (a + b) * x / (a + 1); if (Math.abs(d) < 1e-300) d = 1e-300; d = 1 / d; let h = d;
      for (let m = 1; m < 300; m++) {
        const m2 = 2 * m; let aa = m * (b - m) * x / ((a + m2 - 1) * (a + m2));
        d = 1 + aa * d; if (Math.abs(d) < 1e-300) d = 1e-300; c = 1 + aa / c; if (Math.abs(c) < 1e-300) c = 1e-300; d = 1 / d; h *= d * c;
        aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1));
        d = 1 + aa * d; if (Math.abs(d) < 1e-300) d = 1e-300; c = 1 + aa / c; if (Math.abs(c) < 1e-300) c = 1e-300; d = 1 / d; const del = d * c; h *= del;
        if (Math.abs(del - 1) < 1e-13) break;
      }
      return h;
    };
    return x < (a + 1) / (a + b + 2) ? bt * cf(x, a, b) / a : 1 - bt * cf(1 - x, b, a) / b;
  };
  L.chi2Cdf = (x, k) => L.gammaP(k / 2, x / 2);
  L.tCdf = (t, nu) => { const ib = L.betaI(nu / (nu + t * t), nu / 2, 0.5); return t >= 0 ? 1 - ib / 2 : ib / 2; };
  L.fPdf = (x, d1, d2) => (x <= 0 ? 0 : Math.exp(0.5 * (d1 * Math.log(d1 * x) + d2 * Math.log(d2) - (d1 + d2) * Math.log(d1 * x + d2)) - Math.log(x) - L.lbeta(d1 / 2, d2 / 2)));
  L.fCdf = (x, d1, d2) => (x <= 0 ? 0 : L.betaI(d1 * x / (d1 * x + d2), d1 / 2, d2 / 2));
  L.invert = function (cdf, p, lo, hi) { for (let i = 0; i < 100; i++) { const m = (lo + hi) / 2; if (cdf(m) < p) lo = m; else hi = m; } return (lo + hi) / 2; };
  L.tInv = (p, nu) => L.invert((t) => L.tCdf(t, nu), p, -1e3, 1e3);
  L.chi2Inv = (p, k) => L.invert((x) => L.chi2Cdf(x, k), p, 0, 1e4);
  L.integrate = function (f, a, b, n = 200) { n += n % 2; const h = (b - a) / n; let s = f(a) + f(b); for (let i = 1; i < n; i++) s += f(a + i * h) * (i % 2 ? 4 : 2); return (s * h) / 3; };
  L.lognormPdf = (x, m, s) => (x <= 0 ? 0 : L.normPdf(Math.log(x), m, s) / x);
  L.laplacePdf = (x, m, b) => Math.exp(-Math.abs(x - m) / b) / (2 * b);
  L.cauchyPdf = (x, x0, g) => 1 / (Math.PI * g * (1 + ((x - x0) / g) ** 2));
  L.mvnPdf2 = function (x, y, mu, S) { // 2D Gaussian, S = [[a,b],[b,d]]
    const det = S[0][0] * S[1][1] - S[0][1] * S[1][0];
    const dx = x - mu[0], dy = y - mu[1];
    const q = (S[1][1] * dx * dx - 2 * S[0][1] * dx * dy + S[0][0] * dy * dy) / det;
    return Math.exp(-0.5 * q) / (2 * Math.PI * Math.sqrt(det));
  };

  // ======================================================================
  // Random numbers (seedable)
  // ======================================================================
  L.Random = function (seed) {
    let s = (seed === undefined ? (Math.random() * 2 ** 32) >>> 0 : seed >>> 0) || 1;
    const R = {};
    R.u = function () { // mulberry32
      s = (s + 0x6d2b79f5) >>> 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    let spare = null;
    R.n = function (m = 0, sd = 1) {
      if (spare !== null) { const v = spare; spare = null; return m + sd * v; }
      let u, v, q;
      do { u = 2 * R.u() - 1; v = 2 * R.u() - 1; q = u * u + v * v; } while (q >= 1 || q === 0);
      const f = Math.sqrt((-2 * Math.log(q)) / q);
      spare = v * f;
      return m + sd * u * f;
    };
    R.int = (n) => Math.floor(R.u() * n);
    R.choice = (arr) => arr[R.int(arr.length)];
    R.exp = (lam) => -Math.log(1 - R.u()) / lam;
    R.gamma = function gamma(k, theta = 1) {
      if (k < 1) return gamma(k + 1, theta) * Math.pow(R.u(), 1 / k);
      const d = k - 1 / 3, c = 1 / Math.sqrt(9 * d);
      for (;;) {
        let x, v;
        do { x = R.n(); v = 1 + c * x; } while (v <= 0);
        v = v * v * v;
        const u = R.u();
        if (u < 1 - 0.0331 * x ** 4 || Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v * theta;
      }
    };
    R.beta = (a, b) => { const x = R.gamma(a), y = R.gamma(b); return x / (x + y); };
    R.poisson = function (lam) {
      if (lam > 40) return Math.max(0, Math.round(R.n(lam, Math.sqrt(lam))));
      const Lm = Math.exp(-lam); let k = 0, p = 1;
      do { k++; p *= R.u(); } while (p > Lm);
      return k - 1;
    };
    R.binom = (n, p) => { let k = 0; for (let i = 0; i < n; i++) if (R.u() < p) k++; return k; };
    R.categorical = (probs) => { let u = R.u() * L.sum(probs); for (let i = 0; i < probs.length; i++) { u -= probs[i]; if (u <= 0) return i; } return probs.length - 1; };
    R.shuffle = (a) => { for (let i = a.length - 1; i > 0; i--) { const j = R.int(i + 1); [a[i], a[j]] = [a[j], a[i]]; } return a; };
    R.mvn2 = function (mu, S) { // 2D Gaussian via Cholesky
      const a = Math.sqrt(S[0][0]), b = S[0][1] / a, c = Math.sqrt(Math.max(1e-12, S[1][1] - b * b));
      const z1 = R.n(), z2 = R.n();
      return [mu[0] + a * z1, mu[1] + b * z1 + c * z2];
    };
    return R;
  };
  L.R = L.Random(); // default unseeded generator

  // ======================================================================
  // Linear algebra (plain arrays)
  // ======================================================================
  L.zeros = (r, c) => Array.from({ length: r }, () => new Array(c).fill(0));
  L.eye = (n) => { const I = L.zeros(n, n); for (let i = 0; i < n; i++) I[i][i] = 1; return I; };
  L.T = (A) => A[0].map((_, j) => A.map((r) => r[j]));
  L.matmul = function (A, B) {
    const n = A.length, m = B[0].length, k = B.length, C = L.zeros(n, m);
    for (let i = 0; i < n; i++) for (let p = 0; p < k; p++) { const a = A[i][p]; if (a) for (let j = 0; j < m; j++) C[i][j] += a * B[p][j]; }
    return C;
  };
  L.matvec = (A, v) => A.map((r) => L.dot(r, v));
  L.solve = function (A, b) { // Gaussian elimination with partial pivoting
    const n = A.length, M = A.map((r, i) => [...r, b[i]]);
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      const piv = M[c][c] || 1e-12;
      for (let r = c + 1; r < n; r++) { const f = M[r][c] / piv; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
    }
    const x = new Array(n).fill(0);
    for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / (M[r][r] || 1e-12); }
    return x;
  };
  L.cholesky = function (A, jitter = 0) {
    const n = A.length, Lm = L.zeros(n, n);
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
      let s = A[i][j] + (i === j ? jitter : 0);
      for (let k = 0; k < j; k++) s -= Lm[i][k] * Lm[j][k];
      Lm[i][j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / Lm[j][j];
    }
    return Lm;
  };
  L.cholSolve = function (Lm, b) { // solve (L L^T) x = b
    const n = Lm.length, y = new Array(n), x = new Array(n);
    for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= Lm[i][k] * y[k]; y[i] = s / Lm[i][i]; }
    for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let k = i + 1; k < n; k++) s -= Lm[k][i] * x[k]; x[i] = s / Lm[i][i]; }
    return x;
  };
  L.forwardSolve = function (Lm, b) { const n = Lm.length, y = new Array(n); for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= Lm[i][k] * y[k]; y[i] = s / Lm[i][i]; } return y; };
  // symmetric eigendecomposition (Jacobi). returns {values, vectors} with vectors as columns, sorted desc
  L.eigSym = function (A0) {
    const n = A0.length, A = A0.map((r) => r.slice()), V = L.eye(n);
    for (let sweep = 0; sweep < 60; sweep++) {
      let off = 0;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] ** 2;
      if (off < 1e-20) break;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
        if (Math.abs(A[p][q]) < 1e-15) continue;
        const th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
        const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const akp = A[k][p], akq = A[k][q]; A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq; }
        for (let k = 0; k < n; k++) { const apk = A[p][k], aqk = A[q][k]; A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk; }
        for (let k = 0; k < n; k++) { const vkp = V[k][p], vkq = V[k][q]; V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq; }
      }
    }
    const order = L.range(n).sort((i, j) => A[j][j] - A[i][i]);
    return { values: order.map((i) => A[i][i]), vectors: V.map((r) => order.map((i) => r[i])) };
  };
  // thin SVD by one-sided Jacobi. A: m x n array (m >= n works best). returns {U (m x n), S (n), V (n x n)}
  L.svd = function (A) {
    const m = A.length, n = A[0].length;
    const U = L.range(n).map((j) => Float64Array.from(A, (r) => r[j])); // columns
    const V = L.range(n).map((j) => { const c = new Float64Array(n); c[j] = 1; return c; });
    for (let sweep = 0; sweep < 40; sweep++) {
      let rotated = false;
      for (let p = 0; p < n - 1; p++) for (let q = p + 1; q < n; q++) {
        const up = U[p], uq = U[q];
        let a = 0, b = 0, g = 0;
        for (let i = 0; i < m; i++) { a += up[i] * up[i]; b += uq[i] * uq[i]; g += up[i] * uq[i]; }
        if (Math.abs(g) <= 1e-12 * Math.sqrt(a * b) || g === 0) continue;
        rotated = true;
        const z = (b - a) / (2 * g);
        const t = Math.sign(z || 1) / (Math.abs(z) + Math.sqrt(1 + z * z));
        const c = 1 / Math.sqrt(1 + t * t), s = c * t;
        for (let i = 0; i < m; i++) { const x = up[i], y = uq[i]; up[i] = c * x - s * y; uq[i] = s * x + c * y; }
        const vp = V[p], vq = V[q];
        for (let i = 0; i < n; i++) { const x = vp[i], y = vq[i]; vp[i] = c * x - s * y; vq[i] = s * x + c * y; }
      }
      if (!rotated) break;
    }
    const S = U.map((col) => Math.sqrt(col.reduce((s, v) => s + v * v, 0)));
    const order = L.range(n).sort((i, j) => S[j] - S[i]);
    return {
      S: order.map((i) => S[i]),
      U: order.map((i) => U[i].map((v) => (S[i] > 1e-12 ? v / S[i] : 0))), // array of columns
      V: order.map((i) => V[i]), // array of columns
    };
  };

  // ======================================================================
  // Toy 2D datasets (coordinates roughly in [-1, 1])
  // ======================================================================
  L.data = {
    blobs(n, k, R = L.R, spread = 0.18) {
      const centers = L.range(k).map((i) => [0.62 * Math.cos((2 * Math.PI * i) / k + 0.5), 0.62 * Math.sin((2 * Math.PI * i) / k + 0.5)]);
      const X = [], y = [];
      for (let i = 0; i < n; i++) { const c = i % k; X.push([R.n(centers[c][0], spread), R.n(centers[c][1], spread)]); y.push(c); }
      return { X, y };
    },
    moons(n, R = L.R, noise = 0.08) {
      const X = [], y = [];
      for (let i = 0; i < n; i++) {
        const c = i % 2, t = Math.PI * R.u();
        const x = c ? 1 - Math.cos(t) : Math.cos(t), yy = c ? 0.5 - Math.sin(t) : Math.sin(t);
        X.push([(x - 0.5) * 0.85 + R.n(0, noise), (yy - 0.25) * 0.85 + R.n(0, noise)]); y.push(c);
      }
      return { X, y };
    },
    circles(n, R = L.R, noise = 0.06) {
      const X = [], y = [];
      for (let i = 0; i < n; i++) {
        const c = i % 2, t = 2 * Math.PI * R.u(), r = c ? 0.3 : 0.8;
        X.push([r * Math.cos(t) + R.n(0, noise), r * Math.sin(t) + R.n(0, noise)]); y.push(c);
      }
      return { X, y };
    },
    xor(n, R = L.R, noise = 0.0) {
      const X = [], y = [];
      for (let i = 0; i < n; i++) {
        const a = R.u() * 1.8 - 0.9, b = R.u() * 1.8 - 0.9;
        const px = a + (a > 0 ? 0.05 : -0.05) + R.n(0, noise), py = b + (b > 0 ? 0.05 : -0.05) + R.n(0, noise);
        X.push([px, py]); y.push(a * b > 0 ? 0 : 1);
      }
      return { X, y };
    },
    spiral(n, R = L.R, noise = 0.04, k = 2) {
      const X = [], y = [];
      for (let i = 0; i < n; i++) {
        const c = i % k, t = R.u();
        const r = 0.1 + 0.8 * t, a = 3.6 * t + (2 * Math.PI * c) / k;
        X.push([r * Math.cos(a) + R.n(0, noise), r * Math.sin(a) + R.n(0, noise)]); y.push(c);
      }
      return { X, y };
    },
    gauss2(n, R = L.R, sep = 0.45, sd = 0.25) {
      const X = [], y = [];
      for (let i = 0; i < n; i++) { const c = i % 2, s = c ? 1 : -1; X.push([R.n(s * sep, sd), R.n(s * sep, sd)]); y.push(c); }
      return { X, y };
    },
  };

  // ======================================================================
  // Canvas plotting
  // ======================================================================
  L._plots = [];
  L.niceTicks = function (a, b, target = 6) {
    const span = b - a;
    if (!(span > 0)) return [a];
    const raw = span / target, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= target) || 10 * mag;
    const ticks = [];
    for (let v = Math.ceil(a / step - 1e-9) * step; v <= b + 1e-9 * step; v += step) ticks.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    return ticks;
  };

  class Plot {
    constructor(sel, o = {}) {
      this.canvas = typeof sel === "string" ? document.querySelector(sel) : sel;
      this.ctx = this.canvas.getContext("2d");
      this.o = Object.assign({ xlim: [0, 1], ylim: [0, 1], pad: { l: 44, r: 14, t: 14, b: 34 }, height: 360, aspect: null, equal: false }, o);
      this.o.pad = Object.assign({ l: 44, r: 14, t: 14, b: 34 }, o.pad || {});
      this.xlim = this.o.xlim.slice(); this.ylim = this.o.ylim.slice();
      this.ondraw = null;
      this.ro = new ResizeObserver(() => this.resize());
      this.ro.observe(this.canvas.parentElement);
      this.resize(true);
      L._plots.push(this);
    }
    resize(silent) {
      const w = Math.max(200, this.canvas.parentElement.clientWidth);
      const h = this.o.aspect ? Math.round(w * this.o.aspect) : this.o.height;
      if (w === this.W && h === this.H) return;
      const dpr = window.devicePixelRatio || 1;
      this.W = w; this.H = h; this.dpr = dpr;
      this.canvas.width = Math.round(w * dpr); this.canvas.height = Math.round(h * dpr);
      this.canvas.style.height = h + "px";
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.fitEqual();
      if (!silent) this.redraw();
    }
    fitEqual() { // keep 1:1 aspect when requested by widening the x or y range
      if (!this.o.equal) return;
      const pw = this.W - this.o.pad.l - this.o.pad.r, ph = this.H - this.o.pad.t - this.o.pad.b;
      const [x0, x1] = this.o.xlim, [y0, y1] = this.o.ylim;
      const sx = pw / (x1 - x0), sy = ph / (y1 - y0);
      if (sx > sy) { const cx = (x0 + x1) / 2, half = pw / sy / 2; this.xlim = [cx - half, cx + half]; this.ylim = [y0, y1]; }
      else { const cy = (y0 + y1) / 2, half = ph / sx / 2; this.ylim = [cy - half, cy + half]; this.xlim = [x0, x1]; }
    }
    setLimits(xlim, ylim) { if (xlim) { this.o.xlim = xlim; this.xlim = xlim.slice(); } if (ylim) { this.o.ylim = ylim; this.ylim = ylim.slice(); } this.fitEqual(); }
    redraw() { if (this.ondraw) this.ondraw(this); }
    get pl() { return this.o.pad.l; } get pr() { return this.W - this.o.pad.r; }
    get pt() { return this.o.pad.t; } get pb() { return this.H - this.o.pad.b; }
    X(x) { return this.pl + ((x - this.xlim[0]) / (this.xlim[1] - this.xlim[0])) * (this.pr - this.pl); }
    Y(y) { return this.pb - ((y - this.ylim[0]) / (this.ylim[1] - this.ylim[0])) * (this.pb - this.pt); }
    ix(px) { return this.xlim[0] + ((px - this.pl) / (this.pr - this.pl)) * (this.xlim[1] - this.xlim[0]); }
    iy(py) { return this.ylim[0] + ((this.pb - py) / (this.pb - this.pt)) * (this.ylim[1] - this.ylim[0]); }
    sx(d) { return (d / (this.xlim[1] - this.xlim[0])) * (this.pr - this.pl); } // world length -> px
    sy(d) { return (d / (this.ylim[1] - this.ylim[0])) * (this.pb - this.pt); }

    clear() {
      const c = this.ctx;
      c.save(); c.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      c.fillStyle = L.col("surface"); c.fillRect(0, 0, this.W, this.H); c.restore();
      return this;
    }
    clip(on = true) {
      if (on) { this.ctx.save(); this.ctx.beginPath(); this.ctx.rect(this.pl, this.pt, this.pr - this.pl, this.pb - this.pt); this.ctx.clip(); }
      else this.ctx.restore();
      return this;
    }
    axes(o = {}) {
      const c = this.ctx;
      o = Object.assign({ grid: true, x: true, y: true, xticks: null, yticks: null, xfmt: null, yfmt: null }, o);
      const xt = o.xticks || L.niceTicks(this.xlim[0], this.xlim[1], Math.max(3, Math.floor((this.pr - this.pl) / 80)));
      const yt = o.yticks || L.niceTicks(this.ylim[0], this.ylim[1], Math.max(3, Math.floor((this.pb - this.pt) / 50)));
      c.save();
      c.lineWidth = 1; c.font = "11.5px " + getComputedStyle(document.body).fontFamily;
      if (o.grid) {
        c.strokeStyle = L.col("grid"); c.beginPath();
        if (o.x) for (const t of xt) { const X = Math.round(this.X(t)) + 0.5; c.moveTo(X, this.pt); c.lineTo(X, this.pb); }
        if (o.y) for (const t of yt) { const Y = Math.round(this.Y(t)) + 0.5; c.moveTo(this.pl, Y); c.lineTo(this.pr, Y); }
        c.stroke();
      }
      c.strokeStyle = L.col("axis"); c.beginPath();
      const y0 = L.clamp(this.Y(0), this.pt, this.pb), x0 = L.clamp(this.X(0), this.pl, this.pr);
      if (o.x) { c.moveTo(this.pl, Math.round(o.xAxisAt0 ? y0 : this.pb) + 0.5); c.lineTo(this.pr, Math.round(o.xAxisAt0 ? y0 : this.pb) + 0.5); }
      if (o.y) { c.moveTo(Math.round(o.yAxisAt0 ? x0 : this.pl) + 0.5, this.pt); c.lineTo(Math.round(o.yAxisAt0 ? x0 : this.pl) + 0.5, this.pb); }
      c.stroke();
      c.fillStyle = L.col("ink2");
      const xlw = o.xlabel ? c.measureText(o.xlabel).width + 14 : 0;
      if (o.x) {
        c.textAlign = "center"; c.textBaseline = "top";
        for (const t of xt) {
          const s = o.xfmt ? o.xfmt(t) : L.fmt(t, 3), X = this.X(t);
          if (xlw && X + c.measureText(s).width / 2 > this.pr - xlw) continue; // keep clear of the axis title
          c.fillText(s, X, this.pb + 5);
        }
      }
      if (o.y) {
        c.textAlign = "right"; c.textBaseline = "middle";
        for (const t of yt) c.fillText(o.yfmt ? o.yfmt(t) : L.fmt(t, 3), this.pl - 6, this.Y(t));
      }
      if (o.xlabel) { c.textAlign = "right"; c.textBaseline = "top"; c.fillText(o.xlabel, this.pr, this.pb + 5); }
      if (o.ylabel && o.y && this.ondraw) { // the axis title must not touch the numbers: widen the left margin once and draw again
        const end = this.pt + c.measureText(o.ylabel).width + 7;
        const wide = Math.max(0, ...yt.filter((t) => this.Y(t) < end).map((t) => c.measureText(o.yfmt ? o.yfmt(t) : L.fmt(t, 3)).width));
        const need = Math.min(90, Math.ceil(wide + 6 + 18));
        if (wide && need > this.pl) {
          this.o.pad.l = need; this.fitEqual(); this.canvas.dataset.widened = need;
          if (!this._again) { this._again = true; requestAnimationFrame(() => { this._again = false; this.redraw(); }); }
        }
      }
      if (o.ylabel) { c.save(); c.translate(11, this.pt); c.rotate(-Math.PI / 2); c.textAlign = "right"; c.textBaseline = "middle"; c.fillText(o.ylabel, 0, 0); c.restore(); }
      c.restore();
      return this;
    }
    _style(o, defColor) {
      const c = this.ctx;
      c.strokeStyle = c.fillStyle = o.color || defColor || L.col("s1");
      c.lineWidth = o.width || 2;
      c.globalAlpha = o.alpha === undefined ? 1 : o.alpha;
      c.setLineDash(o.dash || []);
      c.lineJoin = "round"; c.lineCap = "round";
    }
    line(xs, ys, o = {}) {
      const c = this.ctx; c.save(); this._style(o); c.beginPath();
      let started = false;
      for (let i = 0; i < xs.length; i++) {
        if (!isFinite(ys[i]) || !isFinite(xs[i])) { started = false; continue; }
        const X = this.X(xs[i]), Y = L.clamp(this.Y(ys[i]), -1e4, 1e4);
        if (!started) { c.moveTo(X, Y); started = true; } else c.lineTo(X, Y);
      }
      c.stroke(); c.restore(); return this;
    }
    polyline(pts, o = {}) { return this.line(pts.map((p) => p[0]), pts.map((p) => p[1]), o); }
    fn(f, o = {}) {
      const n = o.n || Math.max(100, Math.round((this.pr - this.pl) / 2));
      const a = o.from !== undefined ? o.from : this.xlim[0], b = o.to !== undefined ? o.to : this.xlim[1];
      const xs = L.linspace(a, b, n);
      return this.line(xs, xs.map(f), o);
    }
    area(xs, ys, o = {}) {
      const c = this.ctx, base = o.base === undefined ? 0 : o.base; c.save(); this._style(o);
      c.globalAlpha = o.alpha === undefined ? 0.25 : o.alpha;
      c.beginPath(); c.moveTo(this.X(xs[0]), this.Y(base));
      for (let i = 0; i < xs.length; i++) c.lineTo(this.X(xs[i]), L.clamp(this.Y(ys[i]), -1e4, 1e4));
      c.lineTo(this.X(xs[xs.length - 1]), this.Y(base)); c.closePath(); c.fill(); c.restore(); return this;
    }
    fnArea(f, a, b, o = {}) { const xs = L.linspace(a, b, o.n || 150); return this.area(xs, xs.map(f), o); }
    band(xs, lo, hi, o = {}) {
      const c = this.ctx; c.save(); this._style(o); c.globalAlpha = o.alpha === undefined ? 0.2 : o.alpha;
      c.beginPath();
      xs.forEach((x, i) => (i ? c.lineTo(this.X(x), this.Y(hi[i])) : c.moveTo(this.X(x), this.Y(hi[i]))));
      for (let i = xs.length - 1; i >= 0; i--) c.lineTo(this.X(xs[i]), this.Y(lo[i]));
      c.closePath(); c.fill(); c.restore(); return this;
    }
    bars(xs, hs, width, o = {}) { // centred bars, 1px gap, slightly rounded top
      const c = this.ctx; c.save(); this._style(o);
      const base = o.base || 0;
      for (let i = 0; i < xs.length; i++) {
        if (o.colors) c.fillStyle = o.colors[i];
        const x0 = this.X(xs[i] - width / 2) + 1, x1 = this.X(xs[i] + width / 2) - 1;
        const y0 = this.Y(base), y1 = this.Y(hs[i]);
        const w = Math.max(1, x1 - x0), top = Math.min(y0, y1), h = Math.abs(y1 - y0);
        if (h < 0.5) continue;
        const r = Math.min(3, w / 2, h);
        c.beginPath();
        if (c.roundRect) c.roundRect(x0, top, w, h, hs[i] >= base ? [r, r, 0, 0] : [0, 0, r, r]); else c.rect(x0, top, w, h);
        c.fill();
      }
      c.restore(); return this;
    }
    rect(x0, y0, x1, y1, o = {}) {
      const c = this.ctx; c.save(); this._style(o);
      const X0 = this.X(x0), Y0 = this.Y(y0), X1 = this.X(x1), Y1 = this.Y(y1);
      if (o.fill !== false) { c.globalAlpha = o.alpha === undefined ? 0.2 : o.alpha; c.fillStyle = o.fill || o.color || L.col("s1"); c.fillRect(Math.min(X0, X1), Math.min(Y0, Y1), Math.abs(X1 - X0), Math.abs(Y1 - Y0)); }
      if (o.stroke) { c.globalAlpha = 1; c.strokeStyle = o.stroke; c.lineWidth = o.width || 1; c.strokeRect(Math.min(X0, X1), Math.min(Y0, Y1), Math.abs(X1 - X0), Math.abs(Y1 - Y0)); }
      c.restore(); return this;
    }
    points(pts, o = {}) { // pts: [[x,y],...]
      const c = this.ctx; c.save(); this._style(o);
      const r = o.r || 4, ring = o.ring !== false;
      for (let i = 0; i < pts.length; i++) {
        const p = pts[i];
        c.beginPath(); c.arc(this.X(p[0]), this.Y(p[1]), o.rs ? o.rs[i] : r, 0, 2 * Math.PI);
        c.fillStyle = o.colors ? o.colors[i] : o.color || L.col("s1");
        c.fill();
        if (ring) { c.globalAlpha = 1; c.lineWidth = o.ringWidth || 1.2; c.strokeStyle = o.stroke || L.col("surface"); c.stroke(); c.globalAlpha = o.alpha === undefined ? 1 : o.alpha; }
      }
      c.restore(); return this;
    }
    dot(x, y, o = {}) { return this.points([[x, y]], o); }
    marker(x, y, o = {}) { // hollow ring marker
      const c = this.ctx; c.save(); this._style(o);
      c.beginPath(); c.arc(this.X(x), this.Y(y), o.r || 7, 0, 2 * Math.PI); c.stroke(); c.restore(); return this;
    }
    cross(x, y, o = {}) {
      const c = this.ctx, s = o.size || 7, X = this.X(x), Y = this.Y(y); c.save(); this._style(o); c.lineWidth = o.width || 3;
      c.strokeStyle = L.col("surface"); c.lineWidth = (o.width || 2.5) + 3;
      c.beginPath(); c.moveTo(X - s, Y - s); c.lineTo(X + s, Y + s); c.moveTo(X - s, Y + s); c.lineTo(X + s, Y - s); c.stroke();
      c.strokeStyle = o.color || L.col("ink"); c.lineWidth = o.width || 2.5; c.stroke();
      c.restore(); return this;
    }
    vline(x, o = {}) { return this.line([x, x], [this.ylim[0], this.ylim[1]], Object.assign({ width: 1.5 }, o)); }
    hline(y, o = {}) { return this.line([this.xlim[0], this.xlim[1]], [y, y], Object.assign({ width: 1.5 }, o)); }
    arrow(x0, y0, x1, y1, o = {}) {
      const c = this.ctx; c.save(); this._style(o);
      const X0 = this.X(x0), Y0 = this.Y(y0), X1 = this.X(x1), Y1 = this.Y(y1);
      const a = Math.atan2(Y1 - Y0, X1 - X0), h = o.head || 10, len = Math.hypot(X1 - X0, Y1 - Y0);
      if (len < 1) { c.restore(); return this; }
      c.beginPath(); c.moveTo(X0, Y0); c.lineTo(X1 - Math.cos(a) * h * 0.6, Y1 - Math.sin(a) * h * 0.6); c.stroke();
      c.setLineDash([]); c.beginPath(); c.moveTo(X1, Y1);
      c.lineTo(X1 - h * Math.cos(a - 0.4), Y1 - h * Math.sin(a - 0.4));
      c.lineTo(X1 - h * Math.cos(a + 0.4), Y1 - h * Math.sin(a + 0.4)); c.closePath(); c.fill();
      c.restore(); return this;
    }
    text(s, x, y, o = {}) {
      const c = this.ctx; c.save();
      c.font = `${o.weight || 400} ${o.size || 12}px ` + getComputedStyle(document.body).fontFamily;
      c.fillStyle = o.color || L.col("ink"); c.textAlign = o.align || "left"; c.textBaseline = o.baseline || "middle";
      const X = o.px ? x : this.X(x), Y = o.px ? y : this.Y(y);
      if (o.halo !== false) { c.lineWidth = 3; c.strokeStyle = L.col("surface"); c.lineJoin = "round"; c.strokeText(s, X + (o.dx || 0), Y + (o.dy || 0)); }
      c.fillText(s, X + (o.dx || 0), Y + (o.dy || 0)); c.restore(); return this;
    }
    ellipse(mu, S, nsig = 2, o = {}) { // covariance ellipse
      const a = S[0][0], b = S[0][1], d = S[1][1];
      const tr = (a + d) / 2, det = a * d - b * b, disc = Math.sqrt(Math.max(0, tr * tr - det));
      const l1 = tr + disc, l2 = Math.max(1e-12, tr - disc);
      const ang = Math.abs(b) < 1e-12 ? (a >= d ? 0 : Math.PI / 2) : Math.atan2(l1 - a, b);
      const pts = L.linspace(0, 2 * Math.PI, 80).map((t) => {
        const u = nsig * Math.sqrt(l1) * Math.cos(t), v = nsig * Math.sqrt(l2) * Math.sin(t);
        return [mu[0] + u * Math.cos(ang) - v * Math.sin(ang), mu[1] + u * Math.sin(ang) + v * Math.cos(ang)];
      });
      if (o.fill) { const c = this.ctx; c.save(); c.globalAlpha = o.fillAlpha || 0.12; c.fillStyle = o.fill; c.beginPath(); pts.forEach((p, i) => (i ? c.lineTo(this.X(p[0]), this.Y(p[1])) : c.moveTo(this.X(p[0]), this.Y(p[1])))); c.fill(); c.restore(); }
      return this.polyline(pts, o);
    }
    // scalar/colour field over the plot area. f(x,y) -> [r,g,b] or [r,g,b,a(0..1)]
    field(f, o = {}) {
      const res = o.res || 4;
      const w = Math.ceil((this.pr - this.pl) / res), h = Math.ceil((this.pb - this.pt) / res);
      if (!this._off || this._off.width !== w || this._off.height !== h) { this._off = document.createElement("canvas"); this._off.width = w; this._off.height = h; }
      const octx = this._off.getContext("2d"), img = octx.createImageData(w, h), d = img.data;
      for (let j = 0; j < h; j++) {
        const y = this.iy(this.pt + (j + 0.5) * res);
        for (let i = 0; i < w; i++) {
          const x = this.ix(this.pl + (i + 0.5) * res);
          const col = f(x, y), k = 4 * (j * w + i);
          d[k] = col[0]; d[k + 1] = col[1]; d[k + 2] = col[2]; d[k + 3] = col.length > 3 ? col[3] * 255 : 255;
        }
      }
      octx.putImageData(img, 0, 0);
      const c = this.ctx; c.save(); c.imageSmoothingEnabled = o.smooth !== false;
      c.drawImage(this._off, this.pl, this.pt, w * res, h * res); c.restore();
      return this;
    }
    // iso-lines of f(x,y) at the given levels (marching squares on a pixel grid)
    contour(f, levels, o = {}) {
      const g = o.step || 6, nx = Math.ceil((this.pr - this.pl) / g) + 1, ny = Math.ceil((this.pb - this.pt) / g) + 1;
      const V = [];
      for (let j = 0; j < ny; j++) { const row = []; const y = this.iy(this.pt + j * g); for (let i = 0; i < nx; i++) row.push(f(this.ix(this.pl + i * g), y)); V.push(row); }
      const c = this.ctx; c.save(); this._style(o);
      const segs = [];
      for (const lv of [].concat(levels)) {
        c.beginPath();
        for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
          const a = V[j][i] - lv, b = V[j][i + 1] - lv, d = V[j + 1][i] - lv, e = V[j + 1][i + 1] - lv;
          const pts = [];
          const X0 = this.pl + i * g, Y0 = this.pt + j * g;
          if ((a > 0) !== (b > 0)) pts.push([X0 + g * (a / (a - b)), Y0]);
          if ((b > 0) !== (e > 0)) pts.push([X0 + g, Y0 + g * (b / (b - e))]);
          if ((d > 0) !== (e > 0)) pts.push([X0 + g * (d / (d - e)), Y0 + g]);
          if ((a > 0) !== (d > 0)) pts.push([X0, Y0 + g * (a / (a - d))]);
          if (pts.length >= 2) segs.push([pts[0], pts[1]]);
          if (pts.length === 4) segs.push([pts[2], pts[3]]);
        }
        if (!o.dash) { for (const [p, q] of segs) { c.moveTo(p[0], p[1]); c.lineTo(q[0], q[1]); } c.stroke(); segs.length = 0; continue; }
        // dashed: join the cell pieces into long polylines, or every 6-px piece restarts the dash and looks solid
        const key = (p) => Math.round(p[0] * 10) + "," + Math.round(p[1] * 10), at = new Map(), used = new Uint8Array(segs.length);
        segs.forEach((s, k) => { for (const p of s) { const kk = key(p); if (!at.has(kk)) at.set(kk, []); at.get(kk).push(k); } });
        const next = (p) => { for (const k of at.get(key(p)) || []) if (!used[k]) return k; return -1; };
        for (let k0 = 0; k0 < segs.length; k0++) {
          if (used[k0]) continue; used[k0] = 1; const line = [segs[k0][0], segs[k0][1]];
          for (let end = 0; end < 2; end++) { // grow at the tail, then at the head
            for (;;) { const tip = end ? line[0] : line[line.length - 1], k = next(tip); if (k < 0) break; used[k] = 1;
              const s = segs[k], far = key(s[0]) === key(tip) ? s[1] : s[0]; if (end) line.unshift(far); else line.push(far); }
          }
          c.moveTo(line[0][0], line[0][1]); for (let i = 1; i < line.length; i++) c.lineTo(line[i][0], line[i][1]);
        }
        c.stroke(); segs.length = 0;
      }
      c.restore(); return this;
    }
    // draw an image of a matrix M[r][c] in the world box [x0,x1]x[y0,y1] with colour fn(v) -> [r,g,b]
    matrix(M, colorFn, box, o = {}) {
      const rows = M.length, cols = M[0].length;
      const off = document.createElement("canvas"); off.width = cols; off.height = rows;
      const octx = off.getContext("2d"), img = octx.createImageData(cols, rows);
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) { const col = colorFn(M[r][c], r, c), k = 4 * (r * cols + c); img.data[k] = col[0]; img.data[k + 1] = col[1]; img.data[k + 2] = col[2]; img.data[k + 3] = 255; }
      octx.putImageData(img, 0, 0);
      const [x0, y0, x1, y1] = box || [this.xlim[0], this.ylim[0], this.xlim[1], this.ylim[1]];
      const c = this.ctx; c.save(); c.imageSmoothingEnabled = !!o.smooth;
      c.drawImage(off, this.X(x0), this.Y(y1), this.X(x1) - this.X(x0), this.Y(y0) - this.Y(y1)); c.restore();
      return this;
    }
    // pointer interaction in world coordinates. handlers: down(x,y,e) -> truthy to start drag; drag(x,y,e); up(x,y,e); move(x,y,e); click(x,y,e)
    interact(h) {
      const cv = this.canvas; let dragging = false, moved = false, sx = 0, sy = 0;
      const pos = (e) => { const r = cv.getBoundingClientRect(); return [this.ix(e.clientX - r.left), this.iy(e.clientY - r.top)]; };
      cv.addEventListener("pointerdown", (e) => {
        const [x, y] = pos(e); moved = false; sx = e.clientX; sy = e.clientY;
        dragging = h.down ? !!h.down(x, y, e) : false;
        if (dragging) cv.setPointerCapture(e.pointerId);
      });
      cv.addEventListener("pointermove", (e) => {
        const [x, y] = pos(e);
        if (Math.hypot(e.clientX - sx, e.clientY - sy) > 3) moved = true;
        if (dragging && h.drag) h.drag(x, y, e); else if (h.move) h.move(x, y, e);
      });
      cv.addEventListener("pointerup", (e) => {
        const [x, y] = pos(e);
        if (dragging && h.up) h.up(x, y, e);
        if (!moved && h.click) h.click(x, y, e);
        dragging = false;
      });
      cv.addEventListener("pointerleave", (e) => { if (h.leave) h.leave(e); });
      cv.addEventListener("contextmenu", (e) => { if (h.click) e.preventDefault(); });
      return this;
    }
    nearest(pts, x, y, maxPx = 12) { // index of nearest point within maxPx or -1
      let best = -1, bd = maxPx * maxPx;
      pts.forEach((p, i) => { const d = (this.X(p[0]) - this.X(x)) ** 2 + (this.Y(p[1]) - this.Y(y)) ** 2; if (d < bd) { bd = d; best = i; } });
      return best;
    }
  }
  L.Plot = Plot;

  // ======================================================================
  // Controls
  // ======================================================================
  // spec: { key: {type:'range'|'select'|'check'|'buttons'|'text'|'textarea', label, ...} }
  L.controls = function (sel, spec, onChange) {
    const root = typeof sel === "string" ? document.querySelector(sel) : sel;
    const v = {}, els = {};
    // A slider whose change takes longer than 100 ms waits until it rests for a moment (or is released), so the handle never sticks.
    const cost = {}; let timer = 0, job = null;
    const flush = () => { clearTimeout(timer); if (job) { const j = job; job = null; j(); } };
    const fire = (key) => { if (!onChange) return; const t0 = performance.now(); onChange(key, v); cost[key] = performance.now() - t0; };
    for (const [key, s] of Object.entries(spec)) {
      const div = document.createElement("div");
      div.className = "ctl";
      if (s.wide) div.classList.add("wide");
      const fmt = s.fmt || ((x) => (s.step && s.step < 1 ? (+x).toFixed(Math.max(0, -Math.floor(Math.log10(s.step)))) : x));
      if (s.type === "select") {
        div.innerHTML = `<label>${s.label}</label>`;
        const el = document.createElement("select");
        for (const [val, name] of Object.entries(s.options)) el.add(new Option(name, val));
        el.value = s.value; v[key] = s.value;
        el.oninput = () => { v[key] = el.value; onChange && onChange(key, v); };
        div.appendChild(el); els[key] = el;
      } else if (s.type === "check") {
        div.classList.add("check");
        div.innerHTML = `<input type="checkbox" id="ctl-${key}" ${s.value ? "checked" : ""}><label for="ctl-${key}">${s.label}</label>`;
        const el = div.querySelector("input"); v[key] = !!s.value;
        el.oninput = () => { v[key] = el.checked; onChange && onChange(key, v); };
        els[key] = el;
      } else if (s.type === "buttons") {
        div.classList.add("buttons");
        for (const b of s.items) {
          const el = document.createElement("button");
          el.className = "btn" + (b.primary ? " primary" : "");
          el.textContent = b.label; el.onclick = () => b.onClick(el);
          if (b.id) els[b.id] = el;
          div.appendChild(el);
        }
      } else if (s.type === "text" || s.type === "textarea") {
        div.classList.add("wide");
        div.innerHTML = `<label>${s.label}</label>`;
        const el = document.createElement(s.type === "text" ? "input" : "textarea");
        if (s.type === "text") el.type = "text"; else el.rows = s.rows || 3;
        el.value = s.value; v[key] = s.value; el.spellcheck = false;
        el.oninput = () => { v[key] = el.value; onChange && onChange(key, v); };
        div.appendChild(el); els[key] = el;
        if (s.hint) div.insertAdjacentHTML("beforeend", `<span class="hint">${s.hint}</span>`);
      } else { // range
        if (s.type && s.type !== "range") console.error(`L.controls error: unknown type "${s.type}" for "${key}" (use select, check, buttons, text, textarea or leave out for a slider)`);
        const id = "ctl-" + key;
        div.innerHTML = `<label for="${id}"><span>${s.label}</span><output>${fmt(s.value)}</output></label>
          <input type="range" id="${id}" min="${s.min}" max="${s.max}" step="${s.step || 1}" value="${s.value}">`;
        const el = div.querySelector("input"), out = div.querySelector("output");
        v[key] = +s.value;
        el.oninput = () => {
          out.textContent = fmt(+el.value); job = () => { v[key] = +el.value; fire(key); };
          if (cost[key] > 100) { clearTimeout(timer); timer = setTimeout(flush, 120); } else flush();
        };
        el.onchange = flush;
        el._out = out; el._fmt = fmt; els[key] = el;
      }
      root.appendChild(div);
    }
    L.renderMath(root);
    return {
      v, els,
      set(key, val, fire = false) {
        const el = els[key]; v[key] = val;
        if (el.type === "checkbox") el.checked = !!val; else el.value = val;
        if (el._out) el._out.textContent = el._fmt(val);
        if (fire && onChange) onChange(key, v);
      },
    };
  };

  // readout tiles: L.readout('#readout', {label: value, ...})
  L.readout = function (sel, obj) {
    const root = typeof sel === "string" ? document.querySelector(sel) : sel;
    root.className = "readout";
    root.innerHTML = Object.entries(obj).map(([k, v]) => `<div class="stat"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");
  };
  L.legend = function (sel, items) { // items: [{label, color, kind:'box'|'line'|'dash'|'dot'}]
    const root = typeof sel === "string" ? document.querySelector(sel) : sel;
    root.className = "legend";
    root.innerHTML = items.map((it) => `<span><i class="${it.kind || "box"}" style="background:${it.color};border-color:${it.color}"></i>${it.label}</span>`).join("");
  };

  // animation loop helper: fn(dt) returns false to stop
  L.loop = function (fn) {
    let id = null, last = 0;
    const tick = (t) => {
      const dt = last ? Math.min(0.05, (t - last) / 1000) : 0.016; last = t;
      if (fn(dt) === false) { id = null; ctl.onstop && ctl.onstop(); return; }
      id = requestAnimationFrame(tick);
    };
    const ctl = {
      start() { if (id === null) { last = 0; id = requestAnimationFrame(tick); } return ctl; },
      stop() { if (id !== null) cancelAnimationFrame(id); id = null; ctl.onstop && ctl.onstop(); return ctl; },
      toggle() { return id === null ? ctl.start() : ctl.stop(); },
      get running() { return id !== null; },
    };
    return ctl;
  };
  // bind a play/pause button to a loop
  L.playButton = function (btn, loop, labels = ["▶ Play", "⏸ Pause"]) {
    btn.textContent = loop.running ? labels[1] : labels[0];
    loop.onstop = () => (btn.textContent = labels[0]);
    btn.onclick = () => { loop.toggle(); btn.textContent = loop.running ? labels[1] : labels[0]; };
    if (location.hash === "#autoplay") setTimeout(() => btn.click(), 200); // used by tools/smoke_test.py --autoplay
  };
  // Shows a finished example run when the page opens. run() computes it without drawing; ▶ (and the buttons in `also`)
  // first call reset(), so they start from the beginning. A line under the buttons says so until the visitor changes something.
  // Runs longer than about half a second: pass `draw` and let run() do one small step and return false at the end.
  // The steps then run in the background after loading (long runs redraw now and then), and stop as soon as the visitor touches the lab.
  L.preview = function (btn, run, reset, { also = [], draw = null, text = "The charts show a finished example run. ▶ starts it from the beginning." } = {}) {
    let fresh = true, live = true;
    const note = document.createElement("div"); note.className = "note";
    (btn.closest(".controls") || btn.parentNode).after(note);
    const root = btn.closest(".lab") || document, end = () => { live = false; note.remove(); };
    if (!draw) { const t0 = performance.now(); run(); L.preview.ms = performance.now() - t0; note.textContent = text; }
    else {
      note.textContent = "Computing an example run …"; let shown = performance.now();
      const slice = () => {
        if (!live) return;
        let more = true; const t0 = performance.now();
        for (let i = 0; more && i < 200 && performance.now() - t0 < 20; i++) more = run() !== false;
        if (more) { if (performance.now() - shown > 700) { draw(); shown = performance.now(); } return void setTimeout(slice, 0); }
        note.textContent = text; draw(); L.preview.done = performance.now();
      };
      setTimeout(slice, 50);
    }
    ["input", "change"].forEach((e) => root.addEventListener(e, end, { capture: true, once: true }));
    [btn, ...also].forEach((b) => b.addEventListener("click", () => { end(); if (fresh) { fresh = false; reset(); } }, true));
    root.addEventListener("click", (e) => { if (e.target.closest("button, canvas")) end(); }, true);
  };
  // ======================================================================
  // Mechanism flow: a step-by-step animation of how the method runs.
  // L.flow({ steps: [{ how, title, text, dur, draw(g, p) }], height, state })
  //   how  — index of the matching <li> in .intuition ol.how (highlighted while the step plays; clicking the <li> jumps there)
  //   draw — paints the whole picture of this step; p runs 0→1 over dur seconds and then stays at 1
  // Placed in the lesson right after the intuition box. Uses the drawing kit `g` below, in CSS pixels.
  // ======================================================================
  L.flow = function (o) {
    const steps = o.steps, n = steps.length;
    const sec = document.createElement("section"); sec.className = "flow"; sec.tabIndex = 0;
    sec.innerHTML = `<div class="flow-head"><b>${o.title || "Watch it run"}</b><span class="flow-count"></span></div>
      <div class="flow-viz"><canvas></canvas></div>
      <div class="flow-cap"><div class="flow-title"></div><div class="flow-text"></div></div>
      <div class="flow-bar"><button class="btn flow-prev" type="button" title="Previous step (←)">◀</button><button class="btn primary flow-play" type="button">▶ Play</button><button class="btn flow-next" type="button" title="Next step (→)">▶|</button>
      <div class="flow-dots"></div><div class="flow-speed" role="group" aria-label="Speed"><button type="button" data-v="0.5" title="Half speed">0.5×</button><button type="button" data-v="1" title="Normal speed">1×</button><button type="button" data-v="2" title="Double speed">2×</button></div></div>`;
    const anchor = o.after ? document.querySelector(o.after) : document.querySelector(".lesson .intuition");
    if (anchor) anchor.after(sec); else (document.querySelector(".lesson") || document.body).prepend(sec);
    const cv = sec.querySelector("canvas"), ctx = cv.getContext("2d");
    const $ = (s) => sec.querySelector(s), dots = $(".flow-dots"), how = [...document.querySelectorAll(".intuition ol.how > li")];
    steps.forEach((s, i) => { const d = document.createElement("button"); d.type = "button"; d.className = "flow-dot"; d.title = s.title; d.textContent = i + 1; d.onclick = () => go(i, true); dots.appendChild(d); });
    how.forEach((li) => { const k = steps.findIndex((s) => s.how === how.indexOf(li)); if (k >= 0) { li.classList.add("flow-link"); li.title = "Show this step in the animation"; li.addEventListener("click", (e) => { if (!e.target.closest("a")) { go(k, true); sec.scrollIntoView({ block: "nearest", behavior: "smooth" }); } }); } });
    const reduce = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
    let i = 0, t = 0, playing = false, W = 0, H = 0, visible = true, raf = null, last = 0;
    const g = L.flow.kit(ctx);
    const size = () => { W = Math.max(260, cv.parentElement.clientWidth); H = Math.round(o.height ? (typeof o.height === "function" ? o.height(W) : o.height) : Math.min(420, Math.max(250, W * 0.5)));
      const dpr = window.devicePixelRatio || 1; cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); cv.style.height = H + "px"; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); g.W = W; g.H = H; };
    const dur = (s) => (s.dur || 3);
    const paint = () => {
      const s = steps[i], p = reduce ? 1 : L.clamp(t / dur(s), 0, 1);
      g.clear(); g.step = i; g.t = t;
      try { s.draw(g, p, o.state); } catch (e) { console.error(e); }
    };
    const caption = () => {
      const s = steps[i];
      $(".flow-title").textContent = `${i + 1}. ${s.title}`;
      const tx = $(".flow-text"); tx.innerHTML = s.text || ""; if (window.renderMathInElement) L.renderMath(tx);
      $(".flow-count").textContent = `step ${i + 1} of ${n}`;
      [...dots.children].forEach((d, k) => { d.classList.toggle("on", k === i); d.classList.toggle("done", k < i); });
      how.forEach((li, k) => li.classList.toggle("flow-on", s.how === k));
      sec.dispatchEvent(new CustomEvent("flowstep", { detail: i }));
    };
    const go = (k, stop) => { i = (k + n) % n; t = 0; if (stop) pause(); caption(); paint(); if (!stop && playing) kick(); };
    const tick = (now) => {
      raf = null; if (!playing || !visible) return;
      const dt = last ? Math.min(0.05, (now - last) / 1000) : 0.016; last = now;
      t += dt * speed;
      const s = steps[i];
      if (once && t >= dur(s)) { t = dur(s); paint(); return pause(); }   // show(k): play one step, then hold
      if (t >= dur(s) + (s.hold ?? 1.6)) { if (i < n - 1) { i++; t = 0; caption(); } else { t = dur(s); paint(); return pause(); } }
      paint(); kick();
    };
    const kick = () => { if (raf === null) { last = 0; raf = requestAnimationFrame(tick); } };
    let once = null; // set by show(k): called when that step has finished
    const play = () => { once = null; if (i === n - 1 && t >= dur(steps[i])) go(0); playing = true; $(".flow-play").textContent = "⏸ Pause"; kick(); };
    const pause = () => { playing = false; $(".flow-play").textContent = "▶ Play"; if (once) { const f = once; once = null; f(); } };
    let speed = +localStorage.getItem("iml-flow-speed") || 1; // the reader's last choice, on every page
    const showSpeed = () => sec.querySelectorAll(".flow-speed button").forEach((b) => { const on = +b.dataset.v === speed; b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); });
    sec.querySelectorAll(".flow-speed button").forEach((b) => (b.onclick = () => { speed = +b.dataset.v; try { localStorage.setItem("iml-flow-speed", speed); } catch { /* private mode */ } showSpeed(); }));
    showSpeed();
    $(".flow-play").onclick = () => (playing ? pause() : play());
    $(".flow-prev").onclick = () => go(i - 1, true);
    $(".flow-next").onclick = () => { go(i + 1, true); };
    sec.addEventListener("keydown", (e) => { if (e.key === "ArrowRight") { go(i + 1, true); e.preventDefault(); } if (e.key === "ArrowLeft") { go(i - 1, true); e.preventDefault(); } if (e.key === " ") { playing ? pause() : play(); e.preventDefault(); } });
    if ("IntersectionObserver" in window) new IntersectionObserver((es) => { visible = es[0].isIntersecting; if (visible && playing) kick(); }).observe(sec);
    new ResizeObserver(() => { size(); paint(); }).observe(cv.parentElement);
    L.onTheme(() => { g.colors = {}; paint(); });
    size(); t = dur(steps[0]); caption(); paint();   // opens on the finished picture of step 1
    if (location.hash === "#autoplay") setTimeout(play, 200);
    const fh = location.hash.match(/flow=(\d+)/); if (fh) { go(+fh[1] - 1, true); t = dur(steps[i]); paint(); if (/flowshot/.test(location.hash)) document.body.classList.add("flowshot"); else setTimeout(() => sec.scrollIntoView(), 50); }
    const show = (k) => new Promise((done) => { go(k, true); once = done; playing = true; $(".flow-play").textContent = "⏸ Pause"; kick(); });
    const api = { go: (k) => go(k, true), play, pause, show, redraw: paint, get step() { return i; }, get playing() { return playing; }, get speed() { return speed; }, section: sec, title: o.title || "",
      steps: steps.map((s) => ({ title: s.title, text: s.text || "", how: s.how })) };
    (L.flow.all ||= []).push(api); document.dispatchEvent(new CustomEvent("flowready", { detail: api }));
    return api;
  };

  // Drawing kit for flows: small, theme-aware primitives in CSS pixels.
  L.flow.kit = function (ctx) {
    const g = { ctx, W: 0, H: 0, colors: {} };
    const C = (c) => (c == null ? L.col("ink") : /^(#|rgb|hsl)/.test(c) ? c : (g.colors[c] ||= L.col(c)));
    g.c = C;
    g.a = (c, a) => { c = C(c); return c[0] === "#" ? L.rgba(c, a) : c; };
    g.clear = () => { ctx.clearRect(0, 0, g.W, g.H); };
    g.ease = (p) => (p < 0.5 ? 2 * p * p : 1 - (-2 * p + 2) ** 2 / 2);
    g.seg = (p, a, b) => g.ease(L.clamp((p - a) / (b - a), 0, 1));       // sub-progress of p inside [a, b]
    g.lerp = (a, b, u) => a + (b - a) * u;
    g.font = (size = 13, bold = false, mono = false) => (ctx.font = `${bold ? "650 " : ""}${size}px ${mono ? getComputedStyle(document.body).getPropertyValue("--mono") || "monospace" : getComputedStyle(document.body).getPropertyValue("--font") || "sans-serif"}`);
    g.text = (x, y, s, { size = 13, color = "ink", align = "center", base = "middle", bold = false, mono = false, alpha = 1, max } = {}) => {
      if (alpha <= 0) return; ctx.save(); ctx.globalAlpha = alpha; g.font(size, bold, mono); ctx.fillStyle = C(color); ctx.textAlign = align; ctx.textBaseline = base;
      if (max) { let t = String(s); while (t.length > 2 && ctx.measureText(t).width > max) t = t.slice(0, -2); if (t !== String(s)) t = t.slice(0, -1) + "…"; s = t; }
      ctx.fillText(s, x, y); ctx.restore();
    };
    g.wrap = (x, y, s, w, { size = 12, lh = 1.3, color = "ink", align = "left", alpha = 1, bold = false, mono = false, maxLines = 99 } = {}) => {
      g.font(size, bold, mono); const words = String(s).split(/\s+/); const lines = []; let cur = "";
      for (const wd of words) { const tr = cur ? cur + " " + wd : wd; if (ctx.measureText(tr).width > w && cur) { lines.push(cur); cur = wd; } else cur = tr; }
      if (cur) lines.push(cur); lines.slice(0, maxLines).forEach((l, k) => g.text(x, y + k * size * lh, l, { size, color, align, base: "top", alpha, bold, mono }));
      return Math.min(lines.length, maxLines) * size * lh;
    };
    g.rrect = (x, y, w, h, r = 8) => { ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x, y, w, h, r) : ctx.rect(x, y, w, h); };
    // a labelled box; tone tints the fill with a series colour
    g.box = (x, y, w, h, { tone = null, fill, stroke, text, sub, size = 13, alpha = 1, r = 8, dash, lw = 1.5, glow = 0, color = "ink", bold = true } = {}) => {
      if (alpha <= 0) return; ctx.save(); ctx.globalAlpha = alpha;
      if (glow > 0) { ctx.shadowColor = C(tone || "accent"); ctx.shadowBlur = 14 * glow; }
      g.rrect(x, y, w, h, r); ctx.fillStyle = fill ? C(fill) : tone ? g.a(tone, L.isDark() ? 0.3 : 0.16) : C("surface"); ctx.fill(); ctx.shadowBlur = 0;
      ctx.lineWidth = lw; ctx.strokeStyle = stroke ? C(stroke) : tone ? C(tone) : C("axis"); if (dash) ctx.setLineDash(dash); ctx.stroke(); ctx.restore();
      if (text != null) g.text(x + w / 2, y + h / 2 - (sub ? size * 0.55 : 0), text, { size, bold, alpha, color, max: w - 8 });
      if (sub != null) g.text(x + w / 2, y + h / 2 + size * 0.7, sub, { size: size - 2, color: "ink2", alpha, max: w - 8 });
    };
    // text colour on a solid fill: white, or near-black where white would be too faint (amber, light green, ...)
    g.on = (hex) => {
      if (!/^#[0-9a-f]{6}$/i.test(hex)) return "#ffffff";
      const [r, gr, b] = [1, 3, 5].map((k) => { const v = parseInt(hex.slice(k, k + 2), 16) / 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; });
      return 1.05 / (0.2126 * r + 0.7152 * gr + 0.0722 * b + 0.05) < 2.8 ? "#111111" : "#ffffff";
    };
    g.chip = (x, y, s, { tone = "accent", size = 11.5, alpha = 1, align = "center", mono = false } = {}) => {
      if (alpha <= 0) return; g.font(size, true, mono); const w = ctx.measureText(s).width + 12, h = size + 8;
      const x0 = align === "center" ? x - w / 2 : align === "right" ? x - w : x;
      ctx.save(); ctx.globalAlpha = alpha; g.rrect(x0, y - h / 2, w, h, h / 2); ctx.fillStyle = C(tone); ctx.fill(); ctx.restore();
      g.text(x0 + w / 2, y + 0.5, s, { size, bold: true, color: g.on(C(tone)), alpha, mono }); return w;
    };
    g.dot = (x, y, r, { tone = "s1", fill, stroke, alpha = 1, lw = 1.5, label, lsize = 11, lcolor = "ink" } = {}) => {
      if (alpha <= 0) return; ctx.save(); ctx.globalAlpha = alpha; ctx.beginPath(); ctx.arc(x, y, Math.max(0.5, r), 0, 2 * Math.PI);
      ctx.fillStyle = fill ? C(fill) : C(tone); ctx.fill(); if (stroke) { ctx.lineWidth = lw; ctx.strokeStyle = C(stroke); ctx.stroke(); } ctx.restore();
      if (label != null) g.text(x, y + r + lsize * 0.85, label, { size: lsize, color: lcolor, alpha });
    };
    g.ring = (x, y, r, { tone = "accent", alpha = 1, lw = 2, dash } = {}) => { if (alpha <= 0) return; ctx.save(); ctx.globalAlpha = alpha; ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.lineWidth = lw; ctx.strokeStyle = C(tone); if (dash) ctx.setLineDash(dash); ctx.stroke(); ctx.restore(); };
    g.line = (pts, { color = "axis", lw = 1.5, alpha = 1, dash, close = false, fill } = {}) => {
      if (alpha <= 0 || pts.length < 2) return; ctx.save(); ctx.globalAlpha = alpha; ctx.beginPath(); pts.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); if (close) ctx.closePath();
      if (fill) { ctx.fillStyle = C(fill); ctx.fill(); } ctx.lineWidth = lw; ctx.strokeStyle = C(color); if (dash) ctx.setLineDash(dash); ctx.lineJoin = "round"; ctx.stroke(); ctx.restore();
    };
    // arrow drawn up to fraction p of its length (bend > 0 curves it)
    g.arrow = (x1, y1, x2, y2, { p = 1, color = "ink2", lw = 1.6, alpha = 1, bend = 0, head = 7, dash } = {}) => {
      if (alpha <= 0 || p <= 0) return; const mx = (x1 + x2) / 2 - bend * (y2 - y1), my = (y1 + y2) / 2 + bend * (x2 - x1);
      const pt = (u) => [(1 - u) ** 2 * x1 + 2 * (1 - u) * u * mx + u * u * x2, (1 - u) ** 2 * y1 + 2 * (1 - u) * u * my + u * u * y2];
      const N = 24, pts = []; for (let k = 0; k <= N * p; k++) pts.push(pt(k / N)); pts.push(pt(p));
      g.line(pts, { color, lw, alpha, dash });
      const [ax, ay] = pt(p), [bx, by] = pt(Math.max(0, p - 0.04)), an = Math.atan2(ay - by, ax - bx);
      ctx.save(); ctx.globalAlpha = alpha; ctx.fillStyle = C(color); ctx.beginPath(); ctx.moveTo(ax, ay);
      ctx.lineTo(ax - head * Math.cos(an - 0.45), ay - head * Math.sin(an - 0.45)); ctx.lineTo(ax - head * Math.cos(an + 0.45), ay - head * Math.sin(an + 0.45)); ctx.fill(); ctx.restore();
      return pt;
    };
    // point at fraction u along a polyline
    g.along = (pts, u) => {
      const L2 = [0]; for (let k = 1; k < pts.length; k++) L2.push(L2[k - 1] + Math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]));
      const d = L.clamp(u, 0, 1) * L2[L2.length - 1]; let k = 1; while (k < pts.length - 1 && L2[k] < d) k++;
      const f = (d - L2[k - 1]) / (L2[k] - L2[k - 1] || 1); return [g.lerp(pts[k - 1][0], pts[k][0], f), g.lerp(pts[k - 1][1], pts[k][1], f)];
    };
    // heat-map cells; v in [lo, hi]; hl = [[r, c], ...] outlined
    g.matrix = (x, y, w, h, M, { lo, hi, tone = "s1", hl = [], labels = false, digits = 1, alpha = 1, diverge = false } = {}) => {
      const R = M.length, Cn = M[0].length, cw = w / Cn, ch = h / R; const flat = M.flat(); lo ??= Math.min(...flat); hi ??= Math.max(...flat);
      ctx.save(); ctx.globalAlpha = alpha;
      for (let r = 0; r < R; r++) for (let c = 0; c < Cn; c++) {
        const v = M[r][c]; let col;
        if (diverge) { const m = Math.max(Math.abs(lo), Math.abs(hi)) || 1, u = v / m; col = u >= 0 ? g.a("s1", Math.min(1, Math.abs(u)) * 0.85) : g.a("s2", Math.min(1, Math.abs(u)) * 0.85); }
        else col = g.a(tone, 0.08 + 0.82 * L.clamp((v - lo) / (hi - lo || 1), 0, 1));
        ctx.fillStyle = C("surface"); ctx.fillRect(x + c * cw, y + r * ch, cw, ch); ctx.fillStyle = col; ctx.fillRect(x + c * cw + 0.5, y + r * ch + 0.5, cw - 1, ch - 1);
        if (labels && cw > 22 && ch > 13) g.text(x + (c + 0.5) * cw, y + (r + 0.5) * ch, (+v).toFixed(digits), { size: Math.min(11, ch * 0.6), color: "ink", mono: true });
      }
      ctx.lineWidth = 2; ctx.strokeStyle = C("ink"); hl.forEach(([r, c]) => ctx.strokeRect(x + c * cw + 1, y + r * ch + 1, cw - 2, ch - 2));
      ctx.restore(); return { cw, ch, cell: (r, c) => [x + (c + 0.5) * cw, y + (r + 0.5) * ch] };
    };
    // vertical bars from a baseline; hl = index list emphasised
    g.bars = (x, y, w, h, vals, { tone = "s1", max, hl = [], labels, alpha = 1, gap = 2, toneOf } = {}) => {
      max ??= Math.max(...vals.map(Math.abs), 1e-9); const bw = w / vals.length;
      vals.forEach((v, k) => {
        const bh = (Math.abs(v) / max) * h, t = toneOf ? toneOf(k) : tone;
        ctx.save(); ctx.globalAlpha = alpha * (hl.length && !hl.includes(k) ? 0.35 : 1); g.rrect(x + k * bw + gap / 2, y + h - bh, Math.max(1, bw - gap), bh, Math.min(4, bw / 3)); ctx.fillStyle = C(t); ctx.fill(); ctx.restore();
        if (labels) g.text(x + (k + 0.5) * bw, y + h + 9, labels[k], { size: 10.5, color: "ink2", alpha, max: bw + 6 });
      });
    };
    // document card with text lines; hl = [[lineIndex, tone]] shaded
    g.doc = (x, y, w, h, title, { lines = 4, tone = "s1", alpha = 1, hl = [] } = {}) => {
      g.box(x, y, w, h, { fill: "surface", stroke: "axis", alpha, r: 5, lw: 1 });
      if (title) g.text(x + 6, y + 9, title, { size: 10.5, align: "left", bold: true, alpha, max: w - 10 });
      for (let k = 0; k < lines; k++) { const yy = y + (title ? 20 : 8) + k * ((h - (title ? 26 : 14)) / lines), ln = (w - 12) * (k === lines - 1 ? 0.6 : 0.9);
        const hh = hl.find((q) => q[0] === k); ctx.save(); ctx.globalAlpha = alpha; ctx.fillStyle = hh ? g.a(hh[1], 0.75) : g.a("ink2", 0.28); ctx.fillRect(x + 6, yy, ln, 3); ctx.restore(); }
    };
    return g;
  };
})();
