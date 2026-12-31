"""Writes sitemap.xml from the pages on the site. build_llms.py runs it too, so new model pages are listed."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = "https://chrisshakkour.github.io/"


def pages():
    yield "index.html"
    yield "kb/index.html"
    yield "llms/index.html"
    yield from sorted(f"llms/{p.name}" for p in (ROOT / "llms").glob("*.html") if p.name != "index.html")


def main():
    urls = "".join(f"  <url><loc>{SITE}{p.removesuffix('index.html')}</loc></url>\n" for p in pages())
    (ROOT / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{urls}</urlset>\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
