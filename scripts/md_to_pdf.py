"""Convert a Markdown file to PDF via HTML using xhtml2pdf (no LaTeX/GTK needed).

Usage:
    python scripts/md_to_pdf.py <input.md> <output.pdf>
"""
import sys
from pathlib import Path

import markdown
from xhtml2pdf import pisa

CSS = """
@page {
    size: A4;
    margin: 2.2cm 2.0cm 2.2cm 2.0cm;
}
body {
    font-family: "Georgia", "Times New Roman", serif;
    font-size: 10.5pt;
    line-height: 1.55;
    color: #111;
}
h1 {
    font-size: 16pt;
    font-weight: bold;
    text-align: center;
    margin-top: 0;
    margin-bottom: 4pt;
    border-bottom: 1.5pt solid #333;
    padding-bottom: 4pt;
}
h2 {
    font-size: 12pt;
    font-weight: bold;
    margin-top: 14pt;
    margin-bottom: 4pt;
    border-bottom: 0.5pt solid #ccc;
    padding-bottom: 2pt;
}
h3 {
    font-size: 10.5pt;
    font-weight: bold;
    font-style: italic;
    margin-top: 10pt;
    margin-bottom: 3pt;
}
p { margin: 4pt 0; }
ul, ol { margin: 4pt 0 4pt 18pt; padding: 0; }
li { margin-bottom: 2pt; }
code {
    font-family: "Courier New", Courier, monospace;
    font-size: 8.5pt;
    background: #f4f4f4;
    padding: 0 2pt;
    border-radius: 2pt;
}
pre {
    font-family: "Courier New", Courier, monospace;
    font-size: 8pt;
    background: #f6f6f6;
    border: 0.5pt solid #ddd;
    border-left: 3pt solid #4361EE;
    padding: 6pt 8pt;
    margin: 6pt 0;
    white-space: pre-wrap;
    word-break: break-all;
}
pre code { background: none; padding: 0; font-size: 8pt; }
table {
    width: 100%;
    border-collapse: collapse;
    margin: 8pt 0;
    font-size: 9pt;
}
th {
    background: #4361EE;
    color: white;
    padding: 4pt 6pt;
    text-align: left;
    font-weight: bold;
    font-size: 8.5pt;
}
td {
    padding: 3pt 6pt;
    border-bottom: 0.5pt solid #ddd;
    vertical-align: top;
}
tr:nth-child(even) td { background: #f9f9f9; }
blockquote {
    border-left: 3pt solid #4361EE;
    margin: 6pt 0 6pt 0;
    padding: 4pt 10pt;
    background: #f0f4ff;
    font-style: italic;
    color: #444;
}
img { max-width: 100%; height: auto; }
hr { border: none; border-top: 0.5pt solid #ccc; margin: 12pt 0; }
a { color: #1a5276; text-decoration: none; }
strong { font-weight: bold; }
em { font-style: italic; }
"""

EXTENSIONS = [
    "tables",
    "fenced_code",
    "codehilite",
    "toc",
    "attr_list",
    "def_list",
    "footnotes",
    "md_in_html",
]


def convert(md_path: Path, pdf_path: Path) -> int:
    md_text = md_path.read_text(encoding="utf-8")
    # Replace relative image paths with base64 data URIs so xhtml2pdf can
    # embed them without needing file:// access (which fails on Windows).
    import base64 as _b64
    import re as _re
    img_dir = md_path.resolve().parent
    def _inline_img(m):
        alt, src = m.group(1), m.group(2)
        if src.startswith(("http://", "https://", "data:")):
            return m.group(0)
        candidate = img_dir / src
        if candidate.exists():
            ext = candidate.suffix.lstrip(".").lower()
            mime = "image/png" if ext == "png" else f"image/{ext}"
            b64 = _b64.b64encode(candidate.read_bytes()).decode()
            return f'![{alt}](data:{mime};base64,{b64})'
        return m.group(0)
    md_text = _re.sub(r'!\[([^\]]*)\]\(([^)]+)\)', _inline_img, md_text)

    # Resolve image paths relative to the MD file's directory so xhtml2pdf
    # can find them when referenced as relative paths in the markdown.
    img_base = md_path.resolve().parent.as_uri() + "/"

    html_body = markdown.markdown(
        md_text,
        extensions=EXTENSIONS,
        extension_configs={"codehilite": {"guess_lang": False}},
    )

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<base href="{img_base}"/>
<style>{CSS}</style>
</head>
<body>
{html_body}
</body>
</html>"""

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with open(pdf_path, "wb") as f:
        result = pisa.CreatePDF(html, dest=f, encoding="utf-8")

    return result.err


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <input.md> <output.pdf>")
        sys.exit(1)

    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])

    if not src.exists():
        print(f"ERROR: {src} not found")
        sys.exit(1)

    err = convert(src, dst)
    if err:
        print(f"xhtml2pdf reported errors (err={err}) — PDF may be partial")
    else:
        size_kb = dst.stat().st_size // 1024
        print(f"OK  {dst}  ({size_kb} KB)")
