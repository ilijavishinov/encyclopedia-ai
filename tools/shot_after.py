#!/usr/bin/env python3
"""Screenshot a page AFTER running some JS in it (e.g. train for 3000 steps), optionally in dark mode.
Headless screenshots only capture a few animation frames, so use this to see a lab's trained/finished state.

usage: python3 tools/shot_after.py SLUG "ANCHOR" 'JS to run (e.g. for(let i=0;i<3000;i++) step(); draw();)' OUT.png [--dark] [--full]
The JS is injected after the LAST occurrence of ANCHOR (usually "init(); draw();"). Output is cropped to the lab half
unless --full is given. Needs Pillow for cropping."""
import os, subprocess, sys, tempfile
import atlas
CHROME = next((c for c in ["google-chrome", "chromium", "chromium-browser"] if subprocess.run(["which", c], capture_output=True).returncode == 0), None)
slug, anchor, js, out = sys.argv[1:5]
s = open(atlas.page(slug), encoding="utf-8").read()
assert anchor in s, "anchor not found in page"
i = s.rfind(anchor) + len(anchor)
inj = "\nsetTimeout(()=>{ try {" + js + "} catch(e) { console.log('ERR '+e.message); } }, 50);"
fd, path = tempfile.mkstemp(prefix=f"_shot_{slug}_", suffix=".html", dir=atlas.folder(slug))
os.write(fd, (s[:i] + inj + s[i:]).encode()); os.close(fd)
try:
    with tempfile.TemporaryDirectory() as prof:
        args = [CHROME, "--headless=new", "--disable-gpu", "--no-sandbox", f"--user-data-dir={prof}", "--window-size=1400,1500",
                "--virtual-time-budget=5000", "--hide-scrollbars", f"--screenshot={os.path.abspath(out)}"]
        if "--dark" in sys.argv: args += ["--force-dark-mode", "--blink-settings=preferredColorScheme=0"]
        subprocess.run(args + ["file://" + path], capture_output=True, text=True, timeout=90)
finally:
    os.remove(path)
if "--full" not in sys.argv:
    from PIL import Image
    im = Image.open(out); im.crop((im.width // 2 - 30, 0, im.width, im.height)).save(out)
print(out)
