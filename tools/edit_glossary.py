#!/usr/bin/env python3
"""Edit existing glossary entries (under the shared lock).
usage:
  python3 tools/edit_glossary.py repoint "term" new-slug      # entry containing this name (any alias) links to new-slug
  python3 tools/edit_glossary.py drop-alias "entry first name" "alias"   # remove an over-matching alias
      (the alias may be the first name itself: the next name then becomes the title)
Several operations can be chained: repoint "A" a-slug repoint "B" b-slug ..."""
import fcntl, json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = os.path.join(ROOT, "assets", "glossary.js")
lk = open(os.path.join(ROOT, "tools", ".lock"), "w"); fcntl.flock(lk, fcntl.LOCK_EX)
s = open(p, encoding="utf-8").read()
ENTRY = re.compile(r'G\("([^"]+)",(\s*"(?:[^"\\]|\\.)*",\s*)"([\w-]*)"\)')
args = sys.argv[1:]
if not args or args[0] in ("-h", "--help"): sys.exit(__doc__)
while args:
    op = args.pop(0)
    if op == "repoint":
        name, slug = args.pop(0), args.pop(0); n = 0
        def f(m):
            global n
            if name.lower() in [x.strip().lower() for x in m.group(1).split("|")]:
                n += 1; return f'G("{m.group(1)}",{m.group(2)}{json.dumps(slug)})'
            return m.group(0)
        s = ENTRY.sub(f, s); print(f"repoint {name!r} -> {slug}: {n} entr{'y' if n == 1 else 'ies'}")
    elif op == "drop-alias":
        first, alias = args.pop(0), args.pop(0); n = 0
        def g(m):
            global n
            names = m.group(1).split("|")
            if len(names) > 1 and names[0].lower() == first.lower() and alias.lower() in [x.lower() for x in names]:
                n += 1; names = [x for x in names if x.lower() != alias.lower()]
                return f'G("{"|".join(names)}",{m.group(2)}"{m.group(3)}")'
            return m.group(0)
        s = ENTRY.sub(g, s); print(f"drop-alias {alias!r} from {first!r}: {n}")
    else:
        sys.exit("unknown op " + op)
open(p + ".new", "w", encoding="utf-8").write(s); os.replace(p + ".new", p)
