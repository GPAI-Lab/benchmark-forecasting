"""Assemble and render the NeurIPS 2026 poster (140 x 90 cm landscape, main conference).

    uv run python 4_writeups/poster_NeurIPS/build.py

`layout.html` holds the grid; the text lives in `blocks.html` and is pasted wherever the layout
says `<!-- include: name -->`; the figures come from `make_figures.py`. This writes, next to the
layout, the assembled `poster.html` (open it in a browser to tune), and in `out/`, under the
name `NAME`:

- `NAME.pdf`, the poster at its final size (trim size), vector, with fonts embedded;
- `NAME_bleed.pdf`, the same with a 5 mm bleed on each side (1410 x 910 mm), the file to send
  to a printer that trims the sheet, with its trim box recorded;
- `NAME_bleed_proof.png`, that page with the cut line and the safe zone drawn, to check by eye;
- `NAME_preview.png`, a small render to look at;
- `NAME_upload.png` (4480 x 2880 px), the poster image neurips.cc asks for (PNG, at most
  5120 x 2880 px and 10 MB);
- `NAME_thumb.png`, the thumbnail neurips.cc shows beside the paper (PNG of exactly 320 x 256 px,
  at most 5 MB): not the poster reduced but one of the paper's figures, as the site recommends,
  drawn by `make_figures.py thumbnail` and copied here.

Rendering goes through the installed Google Chrome (Playwright, `channel="chrome"`). After each
render the script reports, for every element marked `data-fit`, how far its content stands from
its bottom edge (a positive number is text running out of its frame) and how much height its
children leave free, gaps included.
"""

import re
import shutil
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright
from pypdf import PdfReader, PdfWriter
from pypdf.generic import RectangleObject

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
NAME = "NeurIPS2026_poster_benchmark_saturation_Andreoletti"
WIDTH_MM, HEIGHT_MM = 1400, 900
PX_PER_MM = 96 / 25.4
WIDTH_PX, HEIGHT_PX = round(WIDTH_MM * PX_PER_MM), round(HEIGHT_MM * PX_PER_MM)
BLEED_MM = 5  # per side; large-format printers usually ask for 3 to 5 mm
SAFE_MM = 3  # the printer's safe zone inside the cut line: nothing important beyond it

FIT_JS = """
() => [...document.querySelectorAll('[data-fit]')].map(box => {
  const frame = box.getBoundingClientRect();
  const style = getComputedStyle(box);
  const inner = frame.bottom - parseFloat(style.paddingBottom);
  let low = -Infinity, right = -Infinity;
  for (const el of box.querySelectorAll('*')) {
    const r = el.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) continue;
    low = Math.max(low, r.bottom);
    right = Math.max(right, r.right);
  }
  const used = [...box.children].reduce((sum, el) => sum + el.getBoundingClientRect().height, 0);
  const free = box.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom)
               - used;
  return {name: box.className || box.tagName.toLowerCase(), over: low - inner,
          wide: right - frame.right, free: free};
})
"""


def assemble() -> Path:
    """Paste the blocks into the layout and write poster.html beside it."""
    blocks = {}
    parts = re.split(r"<!-- block: ([\w-]+) -->", (HERE / "blocks.html").read_text())
    for name, body in zip(parts[1::2], parts[2::2], strict=True):
        blocks[name] = body.strip()

    def paste(match: re.Match) -> str:
        return blocks[match.group(1)]

    html = re.sub(r"<!-- include: ([\w-]+) -->", paste, (HERE / "layout.html").read_text())
    target = HERE / "poster.html"
    target.write_text(html)
    words = len(re.sub(r"<[^>]+>", " ", re.sub(r"<(style|head)\b.*?</\1>", " ", html,
                                                 flags=re.S)).split())
    print(f"{target.name}: about {words} words")
    return target


def render(page, html: Path, stem: str) -> None:
    page.set_viewport_size({"width": WIDTH_PX, "height": HEIGHT_PX})
    page.goto(html.as_uri())
    page.wait_for_load_state("networkidle")
    page.evaluate("document.fonts.ready")
    for box in page.evaluate(FIT_JS):
        over, wide = box["over"] / PX_PER_MM, box["wide"] / PX_PER_MM
        flag = "  <-- OVERFLOW" if over > 0.5 or wide > 0.5 else ""
        free = box["free"] / PX_PER_MM
        print(f"  {box['name'][:22]:22s} bottom {over:+7.1f} mm   free height {free:6.1f} mm{flag}")
    page.pdf(path=str(OUT / f"{stem}.pdf"), width=f"{WIDTH_MM}mm", height=f"{HEIGHT_MM}mm",
             print_background=True, prefer_css_page_size=True)
    bleed(page, stem)


def bleed(page, stem: str) -> None:
    """Write NAME_bleed.pdf: the same poster centred on a page BLEED_MM larger on each side.

    The printer trims the sheet to 1400 x 900 mm, and the cut is never exact; the margin around
    the poster carries the colour of whatever touches the edge (the navy bands of the header and
    footer, the paper in between), so a cut slightly outside the line leaves no white sliver.
    The bands are found on the page, which keeps this independent of each layout's grid.
    """
    edges = page.evaluate("""() => {
      const poster = document.querySelector('.poster').getBoundingClientRect();
      let top = 0, bottom = poster.height;
      for (const band of document.querySelectorAll('.poster > .band')) {
        const r = band.getBoundingClientRect();
        if (Math.abs(r.top - poster.top) < 1) top = r.bottom - poster.top;
        if (Math.abs(r.bottom - poster.bottom) < 1) bottom = r.top - poster.top;
      }
      return {top: top, bottom: bottom};
    }""")
    top = BLEED_MM + edges["top"] / PX_PER_MM
    bottom = BLEED_MM + edges["bottom"] / PX_PER_MM
    width, height = WIDTH_MM + 2 * BLEED_MM, HEIGHT_MM + 2 * BLEED_MM
    # Plain fills, no CSS gradient: Chrome writes a gradient as a PDF shading, which some
    # viewers and RIPs draw with gaps. The paper is the body's colour; two navy strips, behind
    # the poster, carry the header and footer bands out to the edge of the sheet.
    page.add_style_tag(content=f"""
      @page {{ size: {width}mm {height}mm; margin: 0; }}
      body {{ width: {width}mm !important; height: {height}mm !important;
              padding: {BLEED_MM}mm !important; position: relative;
              background: var(--paper) !important; }}
      .bleed-strip {{ position: absolute; left: 0; width: {width}mm; z-index: -1;
                      background: var(--navy); }}""")
    page.evaluate(f"""() => {{
      for (const [y, h] of [[0, {top:.3f}], [{bottom:.3f}, {height - bottom:.3f}]]) {{
        const strip = document.createElement('div');
        strip.className = 'bleed-strip';
        strip.style.top = y + 'mm';
        strip.style.height = h + 'mm';
        document.body.appendChild(strip);
      }}
    }}""")
    path = OUT / f"{stem}_bleed.pdf"
    page.pdf(path=str(path), width=f"{width}mm", height=f"{height}mm",
             print_background=True, prefer_css_page_size=True)
    boxes(path)
    proof(page, stem, width, height)


def boxes(path: Path) -> None:
    """Record the trim and bleed boxes in the PDF, so that a prepress tool (Acrobat: Preferences
    > Page Display > Show art, trim & bleed boxes) draws the cut line where the printer cuts."""
    reader = PdfReader(path)
    writer = PdfWriter(clone_from=reader)
    sheet = writer.pages[0]
    w, h = float(sheet.mediabox.width), float(sheet.mediabox.height)
    b = BLEED_MM * 72 / 25.4
    sheet.trimbox = RectangleObject([b, b, w - b, h - b])
    sheet.bleedbox = RectangleObject([0, 0, w, h])
    with open(path, "wb") as f:
        writer.write(f)


def proof(page, stem: str, width: float, height: float) -> None:
    """NAME_bleed_proof.png, to look at and never to print: the bleed page with the cut line
    (magenta, dashed) and the printer's safe zone, SAFE_MM inside it (green, dotted)."""
    lines = [(BLEED_MM, "0.8mm dashed #e0007a"), (BLEED_MM + SAFE_MM, "0.8mm dotted #1a9e3a")]
    page.add_style_tag(content="".join(
        f"""body::{part} {{ content: ""; position: absolute; z-index: 999; pointer-events: none;
              left: {inset}mm; top: {inset}mm; width: {width - 2 * inset}mm;
              height: {height - 2 * inset}mm; border: {line}; box-sizing: border-box; }}"""
        for part, (inset, line) in zip(("before", "after"), lines, strict=True)))
    page.set_viewport_size({"width": round(width * PX_PER_MM), "height": round(height * PX_PER_MM)})
    path = OUT / f"{stem}_bleed_proof.png"
    page.screenshot(path=str(path))
    image = Image.open(path).convert("RGB")
    image.resize((round(width * 4), round(height * 4)), Image.LANCZOS).save(path, optimize=True)


def screenshots(browser, html: Path, stem: str) -> None:
    """PNG renders: Chrome rasterises at the device scale factor, so one context per size."""
    for suffix, scale in (("preview", 2240 / WIDTH_PX), ("upload", 4480 / WIDTH_PX)):
        context = browser.new_context(viewport={"width": WIDTH_PX, "height": HEIGHT_PX},
                                      device_scale_factor=scale)
        page = context.new_page()
        page.goto(html.as_uri())
        page.wait_for_load_state("networkidle")
        path = OUT / f"{stem}_{suffix}.png"
        page.screenshot(path=str(path))
        context.close()
        # Rounding can add a pixel row; neurips.cc refuses anything above 2880 px high.
        if suffix == "upload":
            Image.open(path).convert("RGB").resize((4480, 2880), Image.LANCZOS).save(
                path, optimize=True)


def thumbnail(stem: str) -> None:
    """Copy the thumbnail drawn by make_figures.py, after checking what neurips.cc requires:
    a PNG of exactly 320 x 256 px, at most 5 MB."""
    source = HERE / "figures" / "thumbnail.png"
    image = Image.open(source)
    if image.format != "PNG" or image.size != (320, 256) or source.stat().st_size > 5e6:
        raise ValueError(f"{source.name}: {image.format} {image.size}, "
                         f"{source.stat().st_size} bytes; neurips.cc wants a PNG of 320 x 256 px")
    shutil.copyfile(source, OUT / f"{stem}_thumb.png")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    html = assemble()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        render(browser.new_page(), html, NAME)
        screenshots(browser, html, NAME)
        browser.close()
    thumbnail(NAME)


if __name__ == "__main__":
    main()
