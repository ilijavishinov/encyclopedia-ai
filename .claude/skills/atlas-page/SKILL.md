---
name: atlas-page
description: Build, extend or fix topic pages of the Interactive ML Atlas in this repo (one concept per page with an intuition box, formulas each explained "in words", hoverable glossary terms and a live canvas lab with knobs). Use when adding or editing pages under topics/, registering topics, working through tools/checklist.txt, adding glossary terms, or verifying lab claims.
---

# Building an Interactive ML Atlas page

Static, dependency-free site: `index.html` (timeline + cards), `glossary.html`, `checklist.html` (topic wishlist),
shared JS in `assets/`. One folder per concept, grouped by site area: `topics/<NN-area>/<slug>/` holds `index.html` (the page),
`<slug>.py` (its Python companion) and the published `figure.webp` + `python.js`. Area folder names are `dir` in the CATS table of
`assets/topics.js`; `tools/atlas.py` finds any page by slug. Open files directly or `python3 -m http.server`.

**Never hand-edit the shared files** `assets/lib.js`, `assets/style.css`, `assets/nn.js`, `assets/tree.js`.
Edit `assets/topics.js`, `assets/glossary.js`, `tools/checklist.txt` and `checklist.html` only through the tools below:
they take a file lock, so several authors can work in parallel. Page-specific helpers go inline in the page's script.
The shell's working directory can reset between commands: always `cd /path/to/repo && …` in the same command.

## Workflow (per page, or per batch of 3–6 pages)

1. **Pick the topic**: the next untagged items in `tools/checklist.txt` (an item is done when its 3rd `|` field is a registered slug).
   Choose a short kebab-case slug; check that `ls -d topics/*/<slug>` finds nothing.
2. **Write the page** with the generator (one heredoc can hold several pages):
   ```bash
   cd REPO && python3 tools/newpage.py <<'EOF'
   @@page my-slug
   cat: numeric            # site category key, see the table below
   year: 1669              # year of the key idea (timeline position)
   title: Root finding: bisection, Newton & secant
   who: Newton (1669); Raphson (1690)
   paper: De analysi (1669)
   blurb: One plain sentence shown on cards and the timeline.
   item: Root finding      # exact checklist item name(s); repeat the line to tag several
   libs: nn                # optional: nn and/or tree
   css: .x{...}            # optional page CSS (one line)
   noterms: rank, margin   # optional: glossary terms used here in another sense (no tooltip)
   @@lesson
   ...lesson HTML...
   @@lab                   # optional; default = canvas#c + div#leg + div#ctl + div#ro
   ...aside HTML...
   @@script
   ...lab JS...
   @@end
   EOF
   ```
   It creates `topics/<NN-area>/<slug>/index.html`, registers the topic, tags the checklist item(s), rebuilds `checklist.html`, and prints
   `PROBLEMS:` if the lesson misses a required part. Re-running with the same slug and title overwrites your page; a
   different title on an existing slug is refused (that slug belongs to another page). To link to another topic write
   `<a href="other-slug.html">`: the tool turns it into the right path and warns if that page does not exist.
3. **Glossary**: add every new technical term the lesson uses (names are matched case-insensitively; first occurrence in a lesson gets a hover tooltip):
   ```bash
   python3 tools/add_glossary.py <<'EOF'
   Newton's method|Newton–Raphson | Root finding by repeatedly jumping to where the tangent line crosses zero. | root-finding
   EOF
   ```
   Format: `name|alias | plain-language definition (1–2 sentences) | slug that explains it`. Existing names are skipped;
   to re-point an existing term to your (more specific) page or drop an over-matching alias use
   `python3 tools/edit_glossary.py repoint "term" your-slug` / `drop-alias "entry first name" "alias"`.
   Matching ignores meaning (e.g. "batch", "precision", "rank" link to their ML senses). If your page uses such a word in
   another sense, switch its tooltip off with a metadata line in newpage.py, `noterms: rank, margin` (no inline scripts, no
   `<wbr>` tricks); check the result with `--dump-dom`. Reword or avoid
   generic aliases (never add one-word aliases like "lattice" or "collision").
4. **Test**: `python3 tools/smoke_test.py slug1 slug2 --autoplay --shots /tmp/<dir>` must print `ok` for each. Pages run side by side (`--jobs N`, default 3; keep the default while other agents are testing).
   Then `python3 tools/shotgrid.py /tmp/<dir>/grid.png /tmp/<dir> slug1 slug2 …` and **look at the image** (Read tool):
   labels overlapping? faint/invisible marks? empty plots? legend present for ≥2 series? readouts sensible?
   Headless screenshots only capture a few animation frames: to see a trained/finished lab use
   `python3 tools/shot_after.py SLUG "init(); draw();" 'for(let i=0;i<3000;i++) step(); draw();' /tmp/x.png [--dark]`.
   Spot-check dark mode: add `--force-dark-mode --blink-settings=preferredColorScheme=0` to a headless Chrome screenshot.
5. **Verify every quantitative claim** in "Try this" and the text by running the lab headlessly:
   `python3 tools/probe.py SLUG "init(); draw();" 'ui.set("k", 3); init(); for(let i=0;i<500;i++) step(); return {loss: lossNow()};'`
   (JS is injected after the LAST occurrence of the anchor and sees all page variables. It runs before KaTeX and the
   glossary have rendered, so check rendered math/tooltips with `--dump-dom` on the real page instead.)
   For theory-vs-lab comparisons prefer exact population curves (no sampling noise); a convenient calibrated toy
   classifier is `p = σ(logit π + d·s − d²/2)` with score `s ~ N(±d/2, 1)`. If the toy behaves differently from
   the textbook story, change the parameters or say so honestly on the page. Never claim a number you did not see.
   **Simulated data:** say so just above "Try this" (`<p><b>About the data.</b> …</p>`: what was simulated, what was built in
   on purpose). If a toy world was tuned until an effect showed, confirm the main effect with 4+ other seeds
   (`build_python.py --try slug 'SEED=1' 'SEED=2' …`).

6. **Python companion** (every page): write `<slug>.py` into the page's folder, then publish it on the page. See the next section.

## Python companion: `topics/<NN-area>/<slug>/<slug>.py`

A short standalone script that computes the page's graphics, for a reader who wants to see and change the real code.
The page shows it in a panel below the lesson (code, figure, printed output). Style references: `topics/*/acf-pacf/acf-pacf.py`,
`topics/*/mlp/mlp.py`, `topics/*/attention/attention.py`.

- **Structure**: docstring (title line + 1–2 plain sentences) → imports → `# --- knobs (same as on the page) ---` with
  UPPER_CASE variables that have the page's default values and a comment listing the options → small functions → compute →
  draw (ONE figure, `layout="constrained"`) → `print` the page's main readouts → `plt.show()`.
- **Implement the method itself** in readable NumPy (no scikit-learn, statsmodels, torch or pandas). SciPy only for things that
  are not the topic: distributions, special functions, a generic optimiser or linear algebra. If the lab is a toy
  simulation, port that same toy with the same constants.
- Same panels as the lab where they translate well; skip pure UI (dragging, animation: show the finished state, or a few snapshots).
- Seeded `np.random.default_rng(SEED)`. Vectorise, but prefer clear over clever; comment the why. About 60–130 lines, lines
  ≤ 110 chars, runs in under 10 s. No imports from this repo, no files read or written, no network.
- Colours: default cycle `"C0"`, `"C1"`, … (the build applies the site palette), `"k"`, `"0.6"`. `ax.grid(False)` on images.
- **Publish**: `.venv/bin/python tools/build_python.py slug1 slug2` (runs each script; failures, warnings from invalid maths and
  scripts over 60 s are refused).
- **Test the knobs**: `.venv/bin/python tools/build_python.py --try slug 'KNOB="option"' 'A=1; B=2'` for every option of every
  select-type knob and for an extreme value of the sliders.
- **Compare with the page**: exact/theoretical quantities must equal the lab's (`tools/probe.py`), random ones must be close.
  A mismatch means a bug in one of the two: find out which, and fix it.
- **Look at the figures**: `.venv/bin/python tools/build_python.py --grid /tmp/<dir>/py.png slug1 slug2 …`, then Read the image.

## Lesson anatomy (required parts, in this order)

```html
<div class="intuition"><b>The intuition</b>
  <p>Plain-language picture of what it is and why it works; an everyday analogy; no symbols needed.</p>
  <div class="how-title">How it works, step by step</div>
  <ol class="how"><li>4–6 concrete steps, light math ok ($…$)</li></ol>
</div>
<h2>Person (year) → later development (year)</h2>
<p>Short history: who, what problem, what changed; modern usage.</p>
$$ display formula $$
<span class="fx"><b>In words:</b> what the formula says and why it has this shape.<span class="sym">$x$ — meaning; $y$ — meaning</span></span>
<!-- 2–4 formulas, EVERY $$…$$ followed by its .fx; optional <h2> sections / <p>s / <div class="callout"> between -->
<div class="callout try"><b>Try this</b><ul><li>3–4 concrete experiments with the lab and what you will see (verified!)</li></ul></div>
<div class="refs">References: Author, "Title" (venue, year); … (real, well-known sources only)</div>
```

Content rules: write for a smart beginner; intuition before formalism; define symbols; one idea per paragraph; mention
pitfalls and when NOT to use the method; connect to neighbouring topics by name (the glossary links them). Use `&lt;` for
`<` inside math and HTML text. **Never write a bare `$` in prose** (KaTeX treats it as math): write "USD 5" or "5 dollars".

## Lab rules

- At least one live canvas that changes with 2–5 controls (sliders/selects/checkboxes/buttons); click/drag interaction where natural.
- Everything is computed in the browser (no network, no images). Use seeded randomness: `const R = L.Random(seed)`.
- Training/animations: `const loop = L.loop(() => { …; draw(); if (done) return false; });` and a button with `id: "play"` plus `L.playButton(ui.els.play, loop, ["▶ Train", "⏸ Pause"])` (the smoke test's `--autoplay` presses it).
- Colours only via `L.col("s1".."s8" | "neutral" | "ink" | "ink2" | "surface")`, `L.seq(t)`, `L.div(t)`, so dark mode works; set `plot.ondraw = draw` so theme changes redraw.
- `L.col("neutral")` is a very light grey (good for fills/reference bands, nearly invisible as a thin line on the light theme): use `ink2` for grey lines. `L.div(t)` maps t>0 to red and t<0 to blue. `L.classTint` gives probs[0] colour s1.
- `P.rect`, `P.area` and `P.band` default to alpha 0.2: pass `alpha: 1` for solid fills.
- Always a legend (`L.legend`) when 2+ series; readouts (`L.readout`) for the key numbers; axis labels on every plot.
- Keep a full redraw under ~30 ms; cap loops (≤ a few thousand steps) and cache expensive curves.
- End the script with the initial call, conventionally `init(); draw();` (used as the probe anchor).

Library reference: [lib-api.md](lib-api.md). Category keys and the checklist-area mapping: [categories.md](categories.md).
