"""Assemble and render the poster variants (140 x 90 cm landscape, NeurIPS 2026 main conference).

    uv run python 4_writeups/poster_NeurIPS/build.py          # every layout_*.html
    uv run python 4_writeups/poster_NeurIPS/build.py A        # one of them

A layout holds the grid; the text lives in `blocks.html` (or in `blocks_X.html` when layout X has
its own, as A2 does for the numbers of a later run) and is pasted wherever the layout says
`<!-- include: name -->`. For each layout X this writes, next to it, the assembled
`poster_X.html` (open it in a browser to tune), and in `out/`:

- `poster_X.pdf`, the file to print, vector, with fonts embedded;
- `poster_X_preview.png`, a small render to look at;
- `poster_X_upload.png` (4480 x 2880 px) and `poster_X_thumb.png` (320 x 206 px), the two images
  neurips.cc asks for (PNG, at most 5120 x 2880 px and 10 MB; thumbnail at most 320 x 256 px).

Rendering goes through the installed Google Chrome (Playwright, `channel="chrome"`). After each
render the script reports, for every element marked `data-fit`, how far its content stands from
its bottom edge (a positive number is text running out of its frame) and how much height its
children leave free, gaps included.
"""

import re
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
WIDTH_MM, HEIGHT_MM = 1400, 900
PX_PER_MM = 96 / 25.4
WIDTH_PX, HEIGHT_PX = round(WIDTH_MM * PX_PER_MM), round(HEIGHT_MM * PX_PER_MM)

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


def assemble(layout: Path) -> Path:
    """Paste the blocks into a layout and write poster_X.html beside it."""
    blocks = {}
    own = HERE / layout.name.replace("layout_", "blocks_")
    source = own if own.exists() else HERE / "blocks.html"
    parts = re.split(r"<!-- block: ([\w-]+) -->", source.read_text())
    for name, body in zip(parts[1::2], parts[2::2], strict=True):
        blocks[name] = body.strip()

    def paste(match: re.Match) -> str:
        return blocks[match.group(1)]

    html = re.sub(r"<!-- include: ([\w-]+) -->", paste, layout.read_text())
    target = HERE / layout.name.replace("layout_", "poster_")
    target.write_text(html)
    words = len(re.sub(r"<[^>]+>", " ", re.sub(r"<(style|head)\b.*?</\1>", " ", html,
                                                 flags=re.S)).split())
    print(f"{target.name}: about {words} words")
    return target


def render(page, html: Path) -> None:
    stem = html.stem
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


def screenshots(browser, html: Path) -> None:
    """PNG renders: Chrome rasterises at the device scale factor, so one context per size."""
    stem = html.stem
    for suffix, scale in (("preview", 2240 / WIDTH_PX), ("upload", 4480 / WIDTH_PX),
                          ("thumb", 320 / WIDTH_PX)):
        context = browser.new_context(viewport={"width": WIDTH_PX, "height": HEIGHT_PX},
                                      device_scale_factor=scale)
        page = context.new_page()
        page.goto(html.as_uri())
        page.wait_for_load_state("networkidle")
        path = OUT / f"{stem}_{suffix}.png"
        page.screenshot(path=str(path))
        context.close()
        # Rounding can add a pixel row; neurips.cc refuses anything above 2880 px high.
        size = {"upload": (4480, 2880), "thumb": (320, 206)}.get(suffix)
        if size:
            Image.open(path).convert("RGB").resize(size, Image.LANCZOS).save(path, optimize=True)


def main() -> None:
    wanted = sys.argv[1:]
    layouts = sorted(HERE.glob("layout_*.html"))
    if wanted:
        layouts = [p for p in layouts if p.stem.removeprefix("layout_") in wanted]
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page()
        for layout in layouts:
            html = assemble(layout)
            render(page, html)
            screenshots(browser, html)
        browser.close()


if __name__ == "__main__":
    main()
