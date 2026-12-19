#!/usr/bin/env python3
"""Add glossary entries from stdin: one per line, 'name|alias | definition | slug'.
Entries whose first name already exists (case-insensitive, any alias) are skipped."""
import fcntl, json, os, re, sys
if len(sys.argv) > 1 or sys.stdin.isatty(): sys.exit(__doc__)
new_lines = sys.stdin.read().splitlines()  # read everything BEFORE taking the lock, so a waiting stdin cannot block others
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = os.path.join(ROOT, "assets", "glossary.js")
lk = open(os.path.join(ROOT, "tools", ".lock"), "w"); fcntl.flock(lk, fcntl.LOCK_EX)  # serialize with other writers
s = open(p, encoding="utf-8").read()
have = set()
for m in re.finditer(r'G\("([^"]+)"', s):
    have.update(n.strip().lower() for n in m.group(1).split("|"))
add, skipped = [], []
for line in new_lines:
    if not line.strip() or line.startswith("#"): continue
    # first " | " ends the names, last " | " starts the slug: the definition itself may contain " | ", as in P(x | y)
    names, _, rest = line.partition(" | "); definition, _, slug = rest.rpartition(" | ")
    names, definition, slug = names.strip(), definition.strip(), slug.strip()
    if not definition or not re.fullmatch(r"[\w-]+", slug):
        print(f"REFUSED (need: names | definition | slug): {line[:90]}"); continue
    if any(n.strip().lower() in have for n in names.split("|")):
        skipped.append(names); continue
    have.update(n.strip().lower() for n in names.split("|"))
    add.append(f"  G({json.dumps(names, ensure_ascii=False)}, {json.dumps(definition, ensure_ascii=False)}, {json.dumps(slug)});\n")
i = s.index("  window.GLOSSARY = out;")
s = s[:i] + "".join(add) + "\n" + s[i:] if add else s
open(p + ".new", "w", encoding="utf-8").write(s); os.replace(p + ".new", p)  # atomic: pages never load a half-written file
print(f"added {len(add)} glossary terms" + (f"; skipped existing: {', '.join(skipped)}" if skipped else ""))
