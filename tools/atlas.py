"""Where everything lives. Shared by the tools in this folder.

topics/<area folder>/<slug>/index.html   the page
                            <slug>.py    its Python companion
                            figure.webp, python.js   published by tools/build_python.py
Areas and their folder names are the CATS table in assets/topics.js.
"""
import os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGISTRY = os.path.join(ROOT, "assets", "topics.js")


def _src():
    return open(REGISTRY, encoding="utf-8").read()


def areas():
    """{area key: folder name}, in site order."""
    return dict(re.findall(r'^  (\w+):\s*\{ name: .*?\bdir: "([^"]+)"', _src(), re.M))


def topics():
    """{slug: area key} of every registered page, in registration order."""
    return dict(re.findall(r'slug: "([^"]+)", cat: "(\w+)"', _src()))


def folder(slug, cat=None):
    """Folder of a page. For a slug that is not registered yet, pass its area key."""
    cat = topics().get(slug, cat)
    if cat is None: raise SystemExit(f"unknown page: {slug} (not in assets/topics.js)")
    return os.path.join(ROOT, "topics", areas()[cat], slug)


def page(slug, cat=None): return os.path.join(folder(slug, cat), "index.html")
def script(slug, cat=None): return os.path.join(folder(slug, cat), slug + ".py")


def link(slug):
    """Relative link from one topic page to another."""
    return f"../../{areas()[topics()[slug]]}/{slug}/index.html"
