#!/usr/bin/env python3
"""Tile the right half (the lab) of page screenshots into one image for quick visual review.
usage: python3 tools/shotgrid.py OUT.png SHOTDIR slug1 slug2 ...   (screenshots from smoke_test.py --shots SHOTDIR)
Needs Pillow."""
import os, sys
from PIL import Image
out, d, names = sys.argv[1], sys.argv[2], sys.argv[3:]
ims = [Image.open(os.path.join(d, n + ".png")) for n in names]
cr = [im.crop((im.width // 2 - 20, 0, im.width, min(im.height, 1200))) for im in ims]
w, h = cr[0].width, max(c.height for c in cr); cols = 4; rows = (len(cr) + cols - 1) // cols
img = Image.new("RGB", (w * cols, h * rows), "white")
for i, c in enumerate(cr): img.paste(c, ((i % cols) * w, (i // cols) * h))
img.resize((img.width // 2, img.height // 2)).save(out)
print(out)
