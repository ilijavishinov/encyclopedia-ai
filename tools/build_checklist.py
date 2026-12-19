#!/usr/bin/env python3
"""Build checklist.html from tools/checklist.txt.
Format: '## Area' lines start an area; item lines are 'name | description | slug?'
(slug present = a page with that slug may already exist; built status is read live from TOPICS)."""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
areas = []
for line in open(os.path.join(ROOT, "tools", "checklist.txt"), encoding="utf-8"):
    line = line.strip()
    if not line: continue
    if line.startswith("## "): areas.append({"name": line[3:], "items": []}); continue
    parts = [p.strip() for p in line.split("|")] + ["", ""]
    areas[-1]["items"].append({"n": parts[0], "d": parts[1], "s": parts[2]})
data = json.dumps(areas, ensure_ascii=False)
html = open(os.path.join(ROOT, "tools", "checklist_template.html"), encoding="utf-8").read().replace("/*DATA*/[]", data)
open(os.path.join(ROOT, "checklist.html"), "w", encoding="utf-8").write(html)
print(f"{sum(len(a['items']) for a in areas)} items in {len(areas)} areas -> checklist.html")
