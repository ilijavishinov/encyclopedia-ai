#!/usr/bin/env python3
"""Hide the names of researchers behind "a researcher" / "researchers".

usage: python3 tools/names.py                 mark all pages, bylines and glossary texts (safe to repeat)
       python3 tools/names.py --undo          write the plain names back
       python3 tools/names.py --check         change nothing; list the doubtful places (kind, context, ⟨name⟩)

A name in the sources becomes <r-n n="Geoffrey Hinton">a researcher</r-n>. assets/lib.js shows the name on hover, or
everywhere when the reader switches "Names" on. Names that belong to a method (Bayes' theorem, Kalman filter) stay.
The dictionary of people comes from the references and bylines; corrections are in tools/names_rules.txt.
"""
import collections, glob, json, os, re, sys
from atlas import ROOT, REGISTRY

GLOSS = os.path.join(ROOT, "assets", "glossary.js")
RULES = os.path.join(ROOT, "tools", "names_rules.txt")
UP = "A-ZÀ-ÖØ-ÞŁŚŠŽČĆŐĐİŞĐ"
LO = "a-zß-öø-ÿłńśšžźżčćőđąęěřğışųūțăă"
WORD = rf"(?:(?:Mc|Mac|O['’]|D['’]|d['’]|L['’])?[{UP}][{LO}]+(?:[{UP}][{LO}]+)?(?:['’][{LO}]{{2,}})?)"
SURW = rf"{WORD}(?:-{WORD})*"
PART = r"(?:(?:[Vv]an der|[Vv]an den|[Vv]an de|[Vv]an ’t|[Vv]an|[Vv]on|[Dd]e la|[Dd]e|[Dd]el|[Dd]ella|[Dd]i|[Dd]a|[Dd]en|[Tt]er|[Dd]os|[Dd]u|[Ll]e|La|El|Al|Ben|bin|al|St\.) ?-?)"
INIT = rf"(?:[{UP}][{LO}]?\.(?:[ \-–]?[{UP}][{LO}]?\.)*)"
AMP = r"(?:&amp;|&|and)"
QUOTED = r"\"[^\"<]{3,300}?\"|“[^”]{3,300}”"


def strip(t): return re.sub(r"<r-n n=(?:\"([^\"]*)\"|'([^']*)')>[^<]*</r-n>", lambda m: m[1] if m[1] is not None else m[2].replace("&#39;", "'"), t)


def rules():
    """[section] followed by one entry per line."""
    out, sec = collections.defaultdict(list), None
    if os.path.exists(RULES):
        for line in open(RULES, encoding="utf-8"):
            line = line.split("#")[0].strip()
            if re.fullmatch(r"\[.+\]", line): sec = line[1:-1]
            elif line: out[sec].append(line)
    return out


def files(): return sorted(glob.glob(os.path.join(ROOT, "topics", "*", "*", "index.html")))


def people(texts, who):
    """Surnames (with how often they are cited) and first names, read from references and bylines."""
    sur, first = collections.Counter(), collections.Counter()
    for t in texts:
        m = re.search(r'class="refs"[^>]*>(.*?)</(?:p|div)>', t, re.S)
        for r in [m[1]] if m else []:
            r = re.sub(QUOTED, '""', re.sub(r"</?a\b[^>]*>", "", r))  # links first: their attributes contain quotation marks
            for a in re.finditer(rf"{INIT} ?({PART}?)({SURW})", r): sur[a[2]] += 1
            for a in re.finditer(rf"(?<![\w.] )({PART}?)({SURW}) et al", r): sur[a[2]] += 1
    for w in who:
        for part in re.split(r";|→", w):
            part = re.sub(r"\([^)]*\)", "", part)
            for a in re.finditer(rf"(?<!\w)({SURW})(?= et al| *(?:,|&|$))", part): sur[a[1]] += 1
    low = collections.Counter()
    for t in texts:
        body = re.split(r"<script>", t)[0]
        low.update(re.findall(rf"(?<![\w'’.\-/]){'[' + LO + ']'}{{2,}}(?!\w)", re.sub(r"<[^>]+>|\$[^$]*\$", " ", body)))
        for a in re.finditer(rf"(?=(?<![\w\-–])({SURW}) (?:{INIT} )?{PART}?({SURW})\b)".replace("", ""), re.sub(r"<[^>]+>", "|", body)):
            if sur[a[2]]: first[a[1]] += 1
    common = {s for s in [*sur, *first] if low[s.lower()] >= 3}
    return sur, first, common



VERB = set("""is was were had has have did does could would then later first also independently originally already once both wrote gave showed saw found built took made began led won held chose left drew
thought knew put set ran drove grew became taught kept said coined asked argued proves shows writes calls call called gives sold met sent spent told lay cut read spoke felt came went got brought broke
himself herself themselves use define defines meant let lets adds never names still simply soon and or in at who whose on""".split())
SOFT = set("use define let gives shows is was were had has have does did would also still already gave then once both needed in at on and or who whose simply never added put set run ran used".split())  # after "Poisson" these say nothing about a person
LINK = set("to for with from as by of that but the a than because while when after before until using via between under over within without during since about against among into through not nor only too".split())
NOUNED = {"based", "distributed", "weighted", "style", "smoothed", "regularized", "penalized", "preconditioned", "supervised", "need", "speed", "seed", "feed", "embed"}


OCC = re.compile(r"((?:(?:[Tt]he|[Aa]n?|[Hh]is|[Hh]er|[Tt]heir) )(?:[\w\-–]+ ){0,4}?(?:[a-z\-]*(?:ologist|onomer|onomist|icist|matician|istician|emist|anist|ineer|scientist|researcher|professor|physician|iatrist|sopher|student|advisor|adviser|"
                 r"colleague|teacher|programmer|officer|blogger|founder|inventor|monk|priest|minister|actuary|clerk|linguist|geneticist|biologist|author|developer|designer|son|brother|daughter|wife|husband|lawyer|monk|nurse|surgeon|sociologist|banker|brewer|journalist|"
                 r"demographer|geographer|cartographer|investor|trader|entrepreneur|epidemiologist|neurologist|anthropologist|consultant|manager|farmer|pioneer|theorist|logician|librarian|agronomist|meteorologist|clergyman|genius)s?)) $")


class Marker:
    def __init__(self, sur, first, common, R):
        words = lambda k: set(" ".join(R[k]).split())
        self.sur = {s for s in sur} - words("not a person") | words("person") | set(R["person, full name"])
        self.mask = re.compile("|".join(map(re.escape, R["not a name"])) or r"(?!)")
        self.common = common | words("needs a first name")
        self.first = (({f for f in first} | {s for s in self.sur if " " not in s}) - common - words("not a first name") - words("not a person")) | words("first name")
        self.method = words("method")
        self.R = R
        self.keep = [re.compile(x) for x in R["keep"]]
        self.epo = words("keeps its name") | set(R["keeps its name, exactly"])
        self.mine = set(R["person, exactly"])
        alt = lambda S: "(?:" + "|".join(f"{re.escape(c)}(?:" + "|".join(re.escape(w[1:]) for w in sorted((w for w in S if w[0] == c), key=len, reverse=True)) + ")" for c in sorted({w[0] for w in S})) + ")"
        S, F = alt(self.sur), alt(self.first)
        one = rf"(?:(?:Sir|Lord|Dr\.|Professor|Prof\.|Reverend|Sergeant|Colonel|Admiral|Father) )?(?:(?P<f%d>(?:{F}[ -])+(?:{INIT} ?)?|{INIT} ?(?:{F} )?))?{PART}?{S}(?:,? Jr\.?)?(?![\w])(?!-[{UP}{LO}])"
        self.re = re.compile(rf"(?<![\w–\-.’'&])(?<![\w]/){one % 1}(?:(?:, ?| ?{AMP} |, {AMP} ){one.replace('(?P<f%d>', '(?:')})*(?: et al\.?)?(?:,? (?:and|with) (?:(?:his|her|their|other|several|many|two|three) )*(?:[a-z]+ )?(?:colleagues?|co-?workers?|collaborators?|coauthors?|co-authors?|others|students?|teams?)\b)?")
        self.doubt, self.log = [], []
        self.example = {k.strip(): v for k, v in (x.split(":", 1) for x in R["example people"])}
        self.page = re.compile(r"(?!)")

    def person(self, g, f, left, right, ref):
        """Is this match a person (True), part of the name of a method (False), or unclear (None)?"""
        for k in self.keep:
            if k.search(left[-60:] + "⟨" + g + "⟩" + right[:60]): return False
        if re.match(r"[–\-/]\w|\w", right) or re.search(r"\w[–\-]$", left): return False
        names = re.findall(rf"{SURW}", re.sub(r" et al.*| (?:and|with) (?:[a-z]+ )*[a-z]+$", "", g))
        many = re.search(rf", | {AMP} ", g)
        method, common = all(n in self.method for n in names), all(n in self.common for n in names)
        if ref or g in self.R["person, full name"]: return True
        if "et al" in g or re.search(r"(?:colleague|worker|collab|author|others|student|team)s?$", g) or f: return True
        if re.match(r",? *\(?(?:in |of |c\. |\w+, )?(?:1[5-9]|20)\d\d\b", right): return not (common and not many) or re.match(r",? ?\(?(?:1[5-9]|20)\d\d", right) is not None
        poss = re.match(r"(?:['’]s|(?<=s)['’]) +([\w\-]+)", right) or (g[-1] == "s" and re.match(r"['’]s? +([\w\-]+)", right))
        if poss:
            key = names[-1] + "'s " + poss[1]
            if key in self.mine: return True
            if poss[1] in self.epo or key in self.epo: return False
            self.doubt.append(("poss", key, left, g, right)); return not common
        n = re.match(r" +([a-z][\w\-]*)", right)
        if n:
            w = n[1]
            if w in VERB or (w.endswith("ed") and w not in NOUNED):
                if common and not many: self.doubt.append(("common", w, left, g, right)); return False
                if method and w in SOFT: self.doubt.append(("method", w, left, g, right)); return False
                self.doubt.append(("verb", w, left, g, right)); return True
            if w not in LINK: self.doubt.append(("noun", w, left, g, right)); return False
        elif re.match(r" +[A-Z]", right): self.doubt.append(("cap", right[:8], left, g, right)); return False
        if common and not many: self.doubt.append(("common", right[:4], left, g, right)); return False
        if method and not (many and re.search(r"&", g)): self.doubt.append(("method", right[:4], left, g, right)); return False
        self.doubt.append(("plain", right[:4], left, g, right)); return True

    def text(self, t, before="", after="", ref=False, who=False):
        """Mark the names in a piece of plain text (no tags, no formulas)."""
        out, last, hide = [], 0, lambda x: "\x01" * len(x[0])
        for m in self.re.finditer(self.page.sub(hide, self.mask.sub(hide, t))):
            g, left, right = m[0], before + t[:m.start()], t[m.end():] + after
            if len(m[0]) < 2: continue
            f = m["f1"]
            ok = self.person(g, f, left, right, ref and (who or f or "et al" in g or re.match(r"[;:.,] *$|^References: *$", left[-2:]) is not None))
            self.log.append((ok, left[-40:], g, right[:40]))
            if not ok: continue
            many = re.search(rf", (?!Jr)| {AMP} | et al|(?:with) ", g)
            start = not left.strip() or re.search(r"(?:[.!?:]|^\W*)[\s\"”)]*$", left) is not None and not re.search(r"\b(?:vs|e\.g|i\.e|cf|al|St|Dr)\.\s*$", left)
            lab, a = ("R" if start else "r") + "esearchers" if many else "A researcher" if start else "a researcher", m.start()
            job = OCC.search(t[last:a])  # "the astronomer Arthur Eddington" -> "the astronomer"
            solo = not job and re.search(r"(?:^|(?<=[.;:(] ))([A-Z]\w*(?:ologist|onomer|onomist|icist|matician|istician|emist|metrician)) $", t[last:a])  # "Statistician George Box" -> "A statistician"
            if job: lab = job[1]; g = job[0] + g; a -= len(job[0])
            elif solo: lab = ("An " if solo[1][0] in "AEIO" else "A ") + solo[1].lower(); g = solo[0] + g; a -= len(solo[0])
            elif re.search(r"\b[Tt]he (?:young |late |great )?$", t[last:a]): k = re.search(r"\b[Tt]he (?:young |late |great )?$", t[last:a])[0]; g = k + g; a -= len(k); lab = lab.capitalize() if k[0] == "T" else lab
            end = m.end()
            pos = re.match(r"['’]s\b|['’](?=\s)", t[end:])
            if pos and (lab.lower() == "researchers" or pos[0] in "'’"): g += pos[0]; lab += "'" if lab.lower() == "researchers" else "'s"; end += len(pos[0])  # "Kingma and Dhariwal's" -> "researchers'"
            q = "'" if '"' in g else '"'
            out += [t[last:a], f'<r-n n="{g}">{lab}</r-n>']; last = end
        return "".join(out) + t[last:]


# a linked title is skipped together with its quotation marks, or the closing mark would seem to open the next title
SKIP = re.compile(r"[\"“]?<a class=\"paper\"[^>]*>.*?</a>[\"”]?|<(script|style|title|code|pre|textarea|option|button)\b.*?</\1>|<!--.*?-->|\$\$.*?\$\$|\$[^$\n]+?\$|\\\(.*?\\\)|<[^>]+>", re.S)


def mark_html(M, h):
    """Mark a page: everything the reader sees as text."""
    slug = re.search(r'data-topic="([^"]+)"', h)
    M.page = re.compile("|".join(re.escape(x.strip()) for x in M.example.get(slug and slug[1], "").split(",") if x.strip()) or r"(?!)")
    plain = lambda s: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", s))
    r0 = re.search(r'class="refs"[^>]*>.*?</(?:p|div)>', h, re.S); r0 = r0.span() if r0 else (0, 0)
    out, pos = [], h.index("<body")
    out.append(h[:pos])
    for m in list(SKIP.finditer(h, pos)) + [None]:
        a, b = pos, m.start() if m else len(h)
        seg = h[a:b]
        if seg.strip():
            # text before and after, up to the end of the block
            L_ = plain(re.split(r"<(?:p|li|h\d|div|td|th|br|b|span class=\"fx\")\b[^>]*>", h[max(0, a - 300):a])[-1]) if a > 300 else ""
            R_ = plain(re.split(r"</(?:p|li|h\d|div|td|th)>", h[b:b + 200])[0])
            ref = r0[0] < a < r0[1]
            if ref:  # titles in quotes stay as they are
                k, done = 0, ""
                for q in list(re.finditer(QUOTED, seg)) + [None]:
                    e = q.start() if q else len(seg)
                    done += M.text(seg[k:e], (L_ + seg[:k]), seg[e:] + R_, True) + (q[0] if q else ""); k = q.end() if q else e
                seg = done
            else: seg = M.text(seg, L_, R_)
        out.append(seg)
        if m: out.append(m[0]); pos = m.end()
    return "".join(out)


def mark_js(M, s, who=False):
    """Mark a text inside a double-quoted JavaScript string (HTML that is inserted later)."""
    M.page = re.compile(r"(?!)")
    s = re.sub(r"<[^>]+>|[^<]+", lambda m: m[0] if m[0][0] == "<" else M.text(m[0].replace('\\"', "\x02"), "", "", who, who), s)
    s = re.sub(r"<r-n n=([\"'])(.*?)\1>", lambda m: "<r-n n='" + m[2].replace("'", "&#39;") + "'>", s)
    return s.replace("\x02", '\\"')


FIELD = re.compile(r'(\b(?:who|paper|blurb): ")((?:[^"\\]|\\.)*)(")')
ENTRY = re.compile(r'(\bG\("(?:[^"\\]|\\.)*", ")((?:[^"\\]|\\.)*)(")')


def mark_python(M, s):
    """Mark the comments and texts of a published script (python.js)."""
    M.page = re.compile(r"(?!)")
    head, body = s[:s.index("{")], s[s.index("{"):s.rindex("}") + 1]
    d = json.loads(body)
    d["code"] = re.sub(r'(<i class="c">|(?:^|:\n *)<i class="s">""")(.*?)(</i>)', lambda m: m[1] + M.text(m[2], "", "") + m[3], d["code"], flags=re.S)
    return head + json.dumps(d, ensure_ascii=False) + s[s.rindex("}") + 1:]


def unmark_python(s):
    d = json.loads(s[s.index("{"):s.rindex("}") + 1]); d["code"] = strip(d["code"])
    return s[:s.index("{")] + json.dumps(d, ensure_ascii=False) + s[s.rindex("}") + 1:]


def load():
    T = {f: strip(open(f, encoding="utf-8").read()) for f in files()}
    reg = strip(open(REGISTRY, encoding="utf-8").read())
    R = rules()
    return T, reg, Marker(*people(T.values(), re.findall(r'who: "((?:[^"\\]|\\.)*)"', reg)), R)


def main():
    T, reg, M = load()
    gl = strip(open(GLOSS, encoding="utf-8").read())
    P = {f: unmark_python(open(f, encoding="utf-8").read()) for f in sorted(glob.glob(os.path.join(ROOT, "topics", "*", "*", "python.js")))}
    new = {**T, REGISTRY: reg, GLOSS: gl, **P}
    if "--undo" not in sys.argv:
        put = lambda m: m[1] + mark_js(M, m[2], m[1].startswith("who")) + m[3]
        new = {**{f: mark_html(M, t) for f, t in T.items()}, REGISTRY: FIELD.sub(put, reg), GLOSS: ENTRY.sub(put, gl), **{f: mark_python(M, s) for f, s in P.items()}}
    if "--check" in sys.argv:
        print(collections.Counter("hidden" if x[0] else "left alone" for x in M.log))
        for kind, word, left, g, right in M.doubt: print(f"{kind:7} {re.sub(chr(10), ' ', left[-40:])}⟨{g}⟩{re.sub(chr(10), ' ', right[:30])}")
        return
    n = 0
    for f, t in new.items():
        if open(f, encoding="utf-8").read() != t: open(f, "w", encoding="utf-8").write(t); n += 1
    print(f"{n} files changed, {sum(t.count('<r-n n=') for t in new.values())} names hidden")


if __name__ == "__main__": main()
