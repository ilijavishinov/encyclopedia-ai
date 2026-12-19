#!/usr/bin/env python3
"""List the display formulas ($$…$$) inside each page's lesson, numbered, so explanations can be attached.
usage: python3 tools/formulas.py slug [slug ...]   (prints slug#k: formula)"""
import re, sys
import atlas
for slug in sys.argv[1:]:
    s = open(atlas.page(slug)).read()
    lesson = s[s.index('<article class="lesson">'):s.index("</article>")]
    for k, m in enumerate(re.finditer(r"\$\$(.+?)\$\$", lesson, re.S)):
        after = lesson[m.end():m.end() + 30]
        flag = " [HAS-FX]" if after.lstrip().startswith('<span class="fx"') else ""
        print(f"{slug}#{k}: {m.group(1).strip()[:230]}{flag}")
