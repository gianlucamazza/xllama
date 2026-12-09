#!/usr/bin/env python3
"""Render UWP package logos and splash from docs/assets/social.svg.

The committed PNGs under uwp/Assets/ are the packaged files. Re-run this
script after editing the SVG. Linux CI checks the PNGs exist and are valid;
it does not need this script's dependencies.

Pins (install to run this script; the Linux test does not need them):
    pip3 install 'cairosvg==2.8.2' 'Pillow==11.3.0'
"""

from __future__ import annotations

import argparse
import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SVG = ROOT / "docs/assets/social.svg"
DEFAULT_OUT = ROOT / "uwp/Assets"

# #0E1116 — same as uap:VisualElements / SplashScreen BackgroundColor.
BG = (0x0E, 0x11, 0x16, 255)
GOLD = (0xE0, 0xA1, 0x5A, 255)
WORDMARK = "xllama"
WORDMARK_FILL = (0xF4, 0xF4, 0xF4, 255)
MARGIN = 0.16
MARK_RASTER_W = 1784
# Below this, 1 px SVG strokes vanish; draw a pixel-snapped panel instead.
SMALL_PX = 100
PANEL_ASPECT = 280 / 150
PANEL_RX_RATIO = 8 / 150
PANEL_BAR_RATIO = 38 / 150
# social.svg draws the mark with 2 px strokes and 4 px teal dots in a 446 px
# wide viewBox. Fitted into a 150 px tile at scale-200 (300 px; Xbox XAML apps
# render at 200 %) that is under 1 px and reads thin on the dashboard (#1052).
# Strokes and dots grow so a stroke lands on at least this many output pixels.
MIN_STROKE_OUT_PX = 2.5
SVG_STROKE = 2.0
SVG_MARK_W = 446
# Dots grow less than strokes: past this they merge into one blob.
MAX_DOT_WEIGHT = 2.0

SCALES = (100, 125, 150, 200, 400)
TARGETSIZES = (16, 24, 32, 48, 256)

# (stem, native_w, native_h, wordmark on Wide and Splash only)
BASES: tuple[tuple[str, int, int, bool], ...] = (
    ("Square44x44Logo", 44, 44, False),
    ("Square71x71Logo", 71, 71, False),
    ("Square150x150Logo", 150, 150, False),
    ("Square310x310Logo", 310, 310, False),
    ("Wide310x150Logo", 310, 150, True),
    ("StoreLogo", 50, 50, False),
    ("SplashScreen", 620, 300, True),
)

# Gold panel + teal dots from social.svg (stroke extends 1 CSS px outside the rect).
MARK_VIEWBOX = "758 208 446 154"
_MARK_GROUPS = re.compile(
    r'(<g fill="none" stroke="#e0a15a".*?</g>)\s*(<g fill="#2f8f92">.*?</g>)',
    re.DOTALL,
)

_FONT_CANDIDATES = (
    Path("/usr/share/fonts/truetype/macos/Inter-Bold.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
)


def scaled(native: int, scale: int) -> int:
    # UWP APPX1619 uses round-half-up (71@150 → 107, 50@125 → 63). Python
    # round() is banker's rounding and yields 106 / 62.
    return (native * scale + 50) // 100


def expected_outputs() -> list[tuple[str, int, int]]:
    """Relative PNG names under uwp/Assets with pixel size (w, h)."""
    out: list[tuple[str, int, int]] = []
    for stem, nw, nh, _word in BASES:
        out.append((f"{stem}.png", nw, nh))
        for scale in SCALES:
            out.append((f"{stem}.scale-{scale}.png", scaled(nw, scale), scaled(nh, scale)))
    for size in TARGETSIZES:
        out.append((f"Square44x44Logo.targetsize-{size}.png", size, size))
        out.append((f"Square44x44Logo.targetsize-{size}_altform-unplated.png", size, size))
    return out


def is_small(width: int, height: int) -> bool:
    """Native sizes <=71 and their scale variants below 100 px."""
    return min(width, height) < SMALL_PX


def mark_weight(mark_w_px: float) -> float:
    """How much to thicken strokes and dots for a mark drawn mark_w_px wide:
    1.0 when a 2 px SVG stroke already lands on MIN_STROKE_OUT_PX."""
    out_stroke = SVG_STROKE * mark_w_px / SVG_MARK_W
    return max(1.0, MIN_STROKE_OUT_PX / out_stroke)


def _weighted(groups: str, weight: float) -> str:
    if weight == 1.0:
        return groups
    groups = groups.replace(
        f'stroke-width="{int(SVG_STROKE)}"', f'stroke-width="{SVG_STROKE * weight:.3f}"', 1
    )
    return re.sub(
        r'(<g fill="#2f8f92">.*?</g>)',
        lambda m: re.sub(r'r="4"', f'r="{4 * min(weight, MAX_DOT_WEIGHT):.3f}"', m.group(1)),
        groups,
        flags=re.DOTALL,
    )


def extract_mark_svg(svg_text: str, weight: float = 1.0) -> str:
    match = _MARK_GROUPS.search(svg_text)
    if not match:
        raise SystemExit("social.svg: gold panel / teal-dot groups not found")
    groups = _weighted(match.group(1) + match.group(2), weight)
    viewbox = MARK_VIEWBOX
    if weight != 1.0:
        # Grow the viewBox so a thicker stroke or dot is not clipped.
        x, y, w, h = (float(v) for v in MARK_VIEWBOX.split())
        pad = max(SVG_STROKE * weight / 2, 4 * min(weight, MAX_DOT_WEIGHT)) + 1
        viewbox = f"{x - pad:.3f} {y - pad:.3f} {w + 2 * pad:.3f} {h + 2 * pad:.3f}"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{viewbox}" '
        f'width="446" height="154">\n{groups}\n</svg>\n'
    )


def _require_render_deps():
    try:
        import cairosvg  # noqa: F401
        from PIL import Image, ImageDraw, ImageFont, PngImagePlugin  # noqa: F401
    except ImportError as err:
        raise SystemExit(
            "gen-uwp-assets.py needs cairosvg==2.8.2 and Pillow==11.3.0\n"
            f"import failed: {err}"
        ) from err


def _font_path() -> Path | None:
    for path in _FONT_CANDIDATES:
        if path.is_file():
            return path
    return None


def rasterize_mark(mark_svg: str):
    import cairosvg
    from PIL import Image

    png = cairosvg.svg2png(
        bytestring=mark_svg.encode("utf-8"),
        output_width=MARK_RASTER_W,
        background_color=None,
    )
    im = Image.open(io.BytesIO(png)).convert("RGBA")
    # Trim fully transparent padding so the 16% canvas margin is the only inset.
    bbox = im.getbbox()
    if bbox is None:
        raise SystemExit("mark raster is empty")
    return im.crop(bbox)


def fit_contain(im, box_w: float, box_h: float):
    from PIL import Image

    bw = max(1.0, box_w)
    bh = max(1.0, box_h)
    scale = min(bw / im.width, bh / im.height)
    nw = max(1, int(round(im.width * scale)))
    nh = max(1, int(round(im.height * scale)))
    if (nw, nh) == im.size:
        return im
    return im.resize((nw, nh), Image.Resampling.LANCZOS)


def compose_small(width: int, height: int):
    """Pixel-snapped gold panel; 2 px stroke; no scatter dots that become noise."""
    from PIL import Image, ImageDraw

    canvas = Image.new("RGBA", (width, height), BG)
    draw = ImageDraw.Draw(canvas)
    stroke = 2
    pad = max(stroke + 1, int(round(min(width, height) * MARGIN)))
    inner_w = max(stroke * 6, width - 2 * pad)
    inner_h = max(stroke * 5, height - 2 * pad)
    if inner_w / inner_h > PANEL_ASPECT:
        ph = inner_h
        pw = max(stroke * 6, int(round(ph * PANEL_ASPECT)))
        if pw > inner_w:
            pw = inner_w
            ph = max(stroke * 5, int(round(pw / PANEL_ASPECT)))
    else:
        pw = inner_w
        ph = max(stroke * 5, int(round(pw / PANEL_ASPECT)))
        if ph > inner_h:
            ph = inner_h
            pw = max(stroke * 6, int(round(ph * PANEL_ASPECT)))
    x0 = (width - pw) // 2
    y0 = (height - ph) // 2
    inset = stroke // 2
    x1 = x0 + pw - 1
    y1 = y0 + ph - 1
    rx = max(1, int(round(ph * PANEL_RX_RATIO)))
    draw.rounded_rectangle(
        [x0 + inset, y0 + inset, x1 - inset, y1 - inset],
        radius=rx,
        outline=GOLD,
        width=stroke,
    )
    ly = y0 + int(round(ph * PANEL_BAR_RATIO))
    ly = min(max(ly, y0 + stroke + inset + 1), y1 - stroke - inset - 1)
    draw.line(
        [(x0 + stroke, ly), (x1 - stroke, ly)],
        fill=GOLD,
        width=stroke,
    )
    return canvas


def compose(mark, width: int, height: int, wordmark: bool):
    from PIL import Image, ImageDraw, ImageFont

    if is_small(width, height) and not wordmark:
        return compose_small(width, height)

    canvas = Image.new("RGBA", (width, height), BG)
    pad_x = width * MARGIN
    pad_y = height * MARGIN
    inner_w = max(1.0, width - 2 * pad_x)
    inner_h = max(1.0, height - 2 * pad_y)

    if not wordmark:
        if callable(mark):
            mark = mark(mark_weight(min(inner_w, inner_h * SVG_MARK_W / 154)))
        fitted = fit_contain(mark, inner_w, inner_h)
        x = (width - fitted.width) // 2
        y = (height - fitted.height) // 2
        canvas.alpha_composite(fitted, (x, y))
        return canvas

    font_size = max(10, int(round(height * 0.12)))
    font_file = _font_path()
    if font_file is None:
        font = ImageFont.load_default()
    else:
        font = ImageFont.truetype(str(font_file), font_size)
    draw = ImageDraw.Draw(canvas)
    bbox = draw.textbbox((0, 0), WORDMARK, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    # Keep a clear gap under the panel (the 4 % gap sat on the splash edge).
    gap = max(12, int(round(height * 0.10)))
    mark_box_h = max(1.0, inner_h - text_h - gap)
    fitted = fit_contain(mark, inner_w, mark_box_h)
    total_h = fitted.height + gap + text_h
    y0 = (height - total_h) // 2
    x_mark = (width - fitted.width) // 2
    canvas.alpha_composite(fitted, (x_mark, y0))
    tx = (width - text_w) // 2 - bbox[0]
    ty = y0 + fitted.height + gap - bbox[1]
    draw.text((tx, ty), WORDMARK, font=font, fill=WORDMARK_FILL)
    return canvas


def write_png(im, path: Path) -> None:
    from PIL.PngImagePlugin import PngInfo

    path.parent.mkdir(parents=True, exist_ok=True)
    rgba = im.convert("RGBA")
    rgba.save(
        path,
        format="PNG",
        optimize=False,
        compress_level=9,
        pnginfo=PngInfo(),
    )


def generate(svg_path: Path, out_dir: Path) -> list[Path]:
    _require_render_deps()
    svg_text = svg_path.read_text(encoding="utf-8")
    mark = rasterize_mark(extract_mark_svg(svg_text))
    weighted: dict[float, object] = {1.0: mark}

    def mark_for(weight: float):
        # Wide and Splash keep the 2 px mark: their wordmark needs the Inter
        # font of the machine that rendered them, so they are not regenerated
        # with this change.
        key = round(weight, 3)
        if key not in weighted:
            weighted[key] = rasterize_mark(extract_mark_svg(svg_text, key))
        return weighted[key]

    written: list[Path] = []
    cache: dict[tuple[int, int, bool], object] = {}
    for name, w, h in expected_outputs():
        wordmark = name.startswith("Wide310x150Logo") or name.startswith("SplashScreen")
        key = (w, h, wordmark)
        if key not in cache:
            cache[key] = compose(mark if wordmark else mark_for, w, h, wordmark)
        dest = out_dir / name
        write_png(cache[key], dest)
        written.append(dest)
    return written


def write_contact_sheet(out_dir: Path, dest: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    thumbs: list[tuple[str, object]] = []
    for stem, nw, nh, _word in BASES:
        path = out_dir / f"{stem}.png"
        thumbs.append((f"{stem} {nw}x{nh}", Image.open(path).convert("RGBA")))
    extras = [
        "Square44x44Logo.scale-200.png",
        "Square44x44Logo.scale-400.png",
        "Square150x150Logo.scale-200.png",
        "SplashScreen.scale-200.png",
        "Square44x44Logo.targetsize-256.png",
    ]
    for name in extras:
        path = out_dir / name
        im = Image.open(path).convert("RGBA")
        thumbs.append((name, im))

    cell = 220
    label_h = 28
    cols = 4
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * (cell + label_h)), (20, 22, 28))
    draw = ImageDraw.Draw(sheet)
    font_file = _font_path()
    font = ImageFont.truetype(str(font_file), 12) if font_file else ImageFont.load_default()
    for i, (label, im) in enumerate(thumbs):
        col, row = i % cols, i // cols
        x0, y0 = col * cell, row * (cell + label_h)
        fitted = fit_contain(im, cell - 16, cell - 16)
        px = x0 + (cell - fitted.width) // 2
        py = y0 + (cell - fitted.height) // 2
        bg = Image.new("RGBA", (cell, cell), BG)
        bg.alpha_composite(fitted.convert("RGBA"), (px - x0, py - y0))
        sheet.paste(bg.convert("RGB"), (x0, y0))
        draw.text((x0 + 6, y0 + cell + 6), label, font=font, fill=(200, 200, 200))
    dest.parent.mkdir(parents=True, exist_ok=True)
    info = __import__("PIL.PngImagePlugin", fromlist=["PngInfo"]).PngInfo()
    sheet.save(dest, format="PNG", optimize=False, compress_level=9, pnginfo=info)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svg", type=Path, default=DEFAULT_SVG)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--contact-sheet", type=Path, default=None)
    args = parser.parse_args(argv)
    written = generate(args.svg, args.out_dir)
    print(f"wrote {len(written)} PNGs under {args.out_dir}")
    if args.contact_sheet is not None:
        write_contact_sheet(args.out_dir, args.contact_sheet)
        print(f"contact sheet {args.contact_sheet}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
