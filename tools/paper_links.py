#!/usr/bin/env python3
"""Link the papers in the reference lists of the pages (and the paper under each page title).

usage: python3 tools/paper_links.py [slug ...] [--lookup] [--byline] [--check]
  (no option)  add links from the cache tools/paper_links.json to the pages; looks nothing up
  --lookup     first look up titles that are not in the cache yet (Crossref and DataCite, both free, no key)
  --byline     also link the paper under each page title (assets/topics.js, field paperUrl)
  --check      report what would change, change nothing

A link is added only when the title found matches the title in the reference almost exactly, the year is
within three years, and one of the authors' surnames matches (when the reference names authors).
A title in italics is a book: journal articles are refused, since a review carries the title of the book.
arXiv numbers and DOIs written in a reference are linked directly. Preprints link to arXiv (free to read),
other papers to their DOI. Run it after adding pages; running it twice changes nothing.
"""
import html, json, os, re, sys, threading, time, unicodedata, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import atlas
from atlas import ROOT

CACHE = os.path.join(ROOT, "tools", "paper_links.json")
UA = {"User-Agent": "atlas-paper-links/1.0"}
REFS = re.compile(r'(<div class="refs">)(.*?)(</div>)', re.S)
YEAR = re.compile(r"\b(1[6-9]\d\d|20[0-3]\d)\b")
ARXIV = re.compile(r"arXiv[: ]\s*(\d{4}\.\d{4,5}|[a-z\-]+/\d{7})(v\d+)?", re.I)
DOI = re.compile(r"\bdoi:\s*(10\.\d{4,9}/[^\s,;)<]+)", re.I)
TITLE = re.compile(r'"([^"<]{4,}?)"|“([^”<]{4,}?)”|<i>([^<]{4,}?)</i>')


def fold(s):
    return unicodedata.normalize("NFKD", html.unescape(s)).encode("ascii", "ignore").decode().lower()


def norm(t):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", fold(re.sub(r"<[^>]+>", "", t))).split())


def surnames(entry):
    """Surnames of the authors named in a reference (hidden names included)."""
    names = re.findall(r'<r-n n=(["\'])(.*?)\1', entry)
    text = " ".join(n for _, n in names) or re.split(r'"|“|<i>', entry)[0]
    text = re.sub(r"\bet al\.?|\band\b|&amp;|&", ",", html.unescape(text))
    out = set()
    for part in re.split(r"[,;]", text):
        words = [w for w in re.findall(r"[A-Za-zÀ-ž'\-]+", part) if len(w) > 1 and not w.isupper()]
        if words: out.add(fold(words[-1]))
    return out


def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return json.load(r)
        except Exception as e:
            if i == tries - 1: raise
            time.sleep(3 * (i + 1) * (4 if "429" in str(e) else 1))


def good(title, year, names, cand_title, cand_year, cand_names):
    a, b = norm(title), norm(cand_title)
    if not a or not b: return False
    words = a.split()
    same = a == b or (len(words) >= 4 and SequenceMatcher(None, a, b).ratio() >= 0.93) or \
        (len(words) >= 5 and b.startswith(a + " ") and len(b.split()) <= len(words) + 8)  # the reference left out a subtitle
    if not same: return False
    if year and cand_year and abs(int(year) - int(cand_year)) > 3: return False
    if names and cand_names: return bool(names & {fold(n).split()[-1] for n in cand_names if n.strip()})
    return len(words) >= 4 and (not names) == (not cand_names) and bool(year and cand_year)  # nobody to compare: demand more


def look(title, year, names, book=False):
    """{url, found, source} or {} (not found)."""
    q = urllib.parse.quote(title)
    found = []
    try:  # arXiv preprints: their DOIs are kept by DataCite
        words = re.sub(r"[^\w\s]+", " ", html.unescape(title)).split()  # punctuation upsets the search
        when = f" AND publicationYear:[{int(year) - 3} TO {int(year) + 3}]" if year else ""
        d = get("https://api.datacite.org/dois?client-id=arxiv.content&page[size]=10&query=" + urllib.parse.quote(f'titles.title:"{" ".join(words)}"{when}'))
        for x in d.get("data", []):
            a = x["attributes"]
            t = (a.get("titles") or [{}])[0].get("title", "")
            if good(title, year, names, t, a.get("publicationYear"), [c.get("familyName") or c.get("name", "") for c in a.get("creators", [])]):
                found.append({"url": "https://arxiv.org/abs/" + a["doi"].split("arxiv.", 1)[1], "found": t, "source": "arxiv"}); break
    except Exception as e:
        print("  datacite:", e, file=sys.stderr)
    if found: return found[0]
    try:
        extra = f"&filter=from-pub-date:{int(year) - 3},until-pub-date:{int(year) + 3}" if year else ""
        if names: extra += "&query.author=" + urllib.parse.quote(" ".join(sorted(names)))
        d = get(f"https://api.crossref.org/works?query.bibliographic={q}&rows=6&select=DOI,title,subtitle,issued,author,type{extra}")
        for x in d["message"]["items"]:
            if x.get("type") in ("peer-review", "component", "dataset", "reference-entry"): continue
            if book and x.get("type") in ("journal-article", "other"): continue  # a review of the book has the same title
            for t in (x.get("title") or [])[:1]:
                full = t + (": " + x["subtitle"][0] if x.get("subtitle") else "")
                y = ((x.get("issued") or {}).get("date-parts") or [[None]])[0][0]
                au = [a.get("family", "") for a in x.get("author", [])]
                if good(title, year, names, t, y, au) or good(title, year, names, full, y, au):
                    return {"url": "https://doi.org/" + x["DOI"], "found": full, "source": "crossref"}
    except Exception as e:
        print("  crossref:", e, file=sys.stderr)
        return None  # try again next time
    return arxiv_search(title, year, names)


ARXIV_LOCK, ARXIV_LAST = threading.Lock(), [0.0]


def arxiv_search(title, year, names):
    """Last resort: arXiv's own search (it asks for one request every three seconds)."""
    words = [w for w in re.sub(r"[^\w\s]+", " ", fold(title)).split() if len(w) > 2][:12]
    if len(words) < 2: return {}
    with ARXIV_LOCK:
        time.sleep(max(0, ARXIV_LAST[0] + 3.1 - time.time()))
        try:
            with urllib.request.urlopen(urllib.request.Request("https://export.arxiv.org/api/query?max_results=5&search_query=" + urllib.parse.quote(" AND ".join("ti:" + w for w in words)), headers=UA), timeout=40) as r:
                xml = r.read().decode()
        except Exception as e:
            print("  arxiv:", e, file=sys.stderr); return None
        finally:
            ARXIV_LAST[0] = time.time()
    for entry in re.findall(r"<entry>(.*?)</entry>", xml, re.S):
        t = html.unescape(re.sub(r"\s+", " ", re.search(r"<title>(.*?)</title>", entry, re.S)[1]))
        y = re.search(r"<published>(\d{4})", entry)[1]
        au = [html.unescape(n) for n in re.findall(r"<name>(.*?)</name>", entry)]
        if good(title, year, names, t, y, au):
            return {"url": "https://arxiv.org/abs/" + re.search(r"<id>https?://arxiv.org/abs/([^<]+?)(v\d+)?</id>", entry)[1], "found": t, "source": "arxiv"}
    return {}


def entries(body):
    """Split a reference list at the semicolons between references (not inside brackets or &amp;)."""
    protected = re.sub(r"&#?\w+;", lambda m: m[0].replace(";", "\0"), body)
    parts, depth, cur = [], 0, ""
    for ch in protected:
        depth += ch in "([" ; depth -= ch in ")]"
        if ch == ";" and depth <= 0: parts.append(cur); cur = ""; depth = 0
        else: cur += ch
    return [p.replace("\0", ";") for p in parts + [cur]]


def info(entry):
    masked = re.sub(r"<(?!/?i>)[^>]*>", lambda t: " " * len(t[0]), entry)  # tags hidden, same positions
    m = TITLE.search(masked)
    title = next((g for g in m.groups() if g), None) if m else None
    years = YEAR.findall(re.sub(r"<[^>]+>|arXiv[: ]\s*\d{4}\.\d+", "", entry))
    return m, title, (years[0] if years else None)


def link(entry, cache):
    """The reference with its paper linked, and the link (or None)."""
    if "<a " in entry: return entry, (re.search(r'href="([^"]+)"', entry) or [None, None])[1]
    m, title, year = info(entry)
    url = None
    a = ARXIV.search(entry); d = DOI.search(entry)
    if a: url = "https://arxiv.org/abs/" + a[1]
    elif d: url = "https://doi.org/" + d[1].rstrip(".")
    elif title:
        hit = cache.get(f"{norm(title)}|{year}")
        url = hit.get("url") if hit else None
    if not url: return entry, None
    url = url.replace("<", "%3C").replace(">", "%3E").replace("#", "%23")  # some old DOIs contain them
    tag = f'<a class="paper" href="{url}" target="_blank" rel="noopener">'
    if m:
        s, e = m.span(next(i for i in (1, 2, 3) if m[i]))
        return entry[:s] + tag + entry[s:e] + "</a>" + entry[e:], url
    target = a or d  # no title: link the identifier itself
    return entry[:target.start()] + tag + target[0] + "</a>" + entry[target.end():], url


def main():
    args = sys.argv[1:]
    check, lookup, byline = "--check" in args, "--lookup" in args, "--byline" in args
    known = atlas.topics()
    slugs = [a for a in args if not a.startswith("--")] or list(known)
    cache = json.load(open(CACHE, encoding="utf-8")) if os.path.exists(CACHE) else {}
    pages = {s: open(atlas.page(s), encoding="utf-8").read() for s in slugs if os.path.exists(atlas.page(s))}

    if lookup:
        todo = {}
        for s, h in pages.items():
            for rm in REFS.finditer(h):
                for e in entries(rm[2]):
                    m, title, year = info(e)
                    if title and "<a " not in e and not ARXIV.search(e) and not DOI.search(e) and f"{norm(title)}|{year}" not in cache:
                        todo[f"{norm(title)}|{year}"] = (html.unescape(title), year, surnames(e), bool(m[3]))  # in italics: a book
        print(f"looking up {len(todo)} titles", flush=True)
        done = [0]
        def one(item):
            k, (t, y, n, book) = item
            r = look(t, y, n, book)
            done[0] += 1
            if done[0] % 100 == 0:
                print(f"  {done[0]}/{len(todo)}", flush=True)
                json.dump(cache, open(CACHE + ".tmp", "w"), ensure_ascii=False, indent=0, sort_keys=True); os.replace(CACHE + ".tmp", CACHE)
            return k, r
        with ThreadPoolExecutor(4) as pool:
            for k, r in pool.map(one, todo.items()):
                if r is not None: cache[k] = r
        json.dump(cache, open(CACHE + ".tmp", "w"), ensure_ascii=False, indent=0, sort_keys=True); os.replace(CACHE + ".tmp", CACHE)

    total = linked = changed = 0
    first = {}
    for s, h in pages.items():
        def fix(rm):
            nonlocal total, linked
            out = []
            for e in entries(rm[2]):
                new, url = link(e, cache); out.append(new)
                total += 1; linked += bool(url)
                if url: first.setdefault(s, []).append((info(e)[1] or "", url))
            return rm[1] + ";".join(out) + rm[3]
        new = REFS.sub(fix, h)
        if new != h:
            changed += 1
            if not check: open(atlas.page(s), "w", encoding="utf-8").write(new)
    print(f"{linked} of {total} references linked; {changed} pages {'would change' if check else 'changed'}")

    if byline:  # the paper under the title: the reference on the same page with the most similar title
        p = os.path.join(ROOT, "assets", "topics.js"); src = open(p, encoding="utf-8").read(); n = 0
        def put(m):
            nonlocal n
            slug, paper = m[1], re.sub(r"\s*\([^)]*\)\s*$", "", html.unescape(m[3]))
            best = max(((SequenceMatcher(None, norm(paper), norm(t)).ratio(), u) for t, u in first.get(slug, [])), default=(0, None))
            line = re.sub(r', paperUrl: "[^"]*"', "", m[0])
            if best[0] >= 0.9:
                n += 1; line = line.replace(f'paper: "{m[3]}"', f'paper: "{m[3]}", paperUrl: "{best[1]}"')
            return line
        new = re.sub(r'\{ slug: "([^"]+)"(.*?)paper: "((?:[^"\\]|\\.)*)"(?:, paperUrl: "[^"]*")?', put, src, flags=re.S)
        print(f"{n} pages link the paper under their title")
        if not check and new != src: open(p, "w", encoding="utf-8").write(new)


if __name__ == "__main__":
    main()
