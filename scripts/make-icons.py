"""Draw the web-app icons (PWA manifest, Apple touch icon, favicon) from the header's brand mark.

The mark is `.brand-mark` in frontend/src/style.css: a rounded square in the accent purple with a bold "A"
in the near-black text colour. Re-run after changing the colours:

    python scripts/make-icons.py            # writes frontend/public/icons/*.png
    python scripts/make-icons.py OUT_DIR

Needs Pillow. Each icon is drawn at 4x and scaled down, because Pillow's shapes have no anti-aliasing.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ACCENT = (0xA8, 0x8C, 0xFF)  # --accent
INK = (0x17, 0x12, 0x1F)  # .brand-mark color
RADIUS = 10 / 31  # .brand-mark: border-radius 10px on a 31px square
SUPERSAMPLE = 4

# A bold sans that is likely to exist: Windows, then common Linux fonts, then Pillow's own.
FONTS = [
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "DejaVuSans-Bold.ttf",
]


def load_font(px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in FONTS:
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            continue
    return ImageFont.load_default(px)


def draw_icon(size: int, *, full_bleed: bool, letter_height: float) -> Image.Image:
    """`full_bleed`: fill the whole square (maskable / Apple icons are cropped by the OS).
    `letter_height`: height of the A's ink as a fraction of the icon."""
    big = size * SUPERSAMPLE
    image = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    if full_bleed:
        draw.rectangle((0, 0, big, big), fill=ACCENT)
    else:
        draw.rounded_rectangle((0, 0, big - 1, big - 1), radius=round(big * RADIUS), fill=ACCENT)

    # Size the font so the glyph's ink (not its line box) has the wanted height, then centre the ink.
    target = big * letter_height
    font = load_font(round(target))
    left, top, right, bottom = font.getbbox("A")
    font = load_font(round(target * target / (bottom - top)))
    left, top, right, bottom = font.getbbox("A")
    x = (big - (right - left)) / 2 - left
    y = (big - (bottom - top)) / 2 - top
    draw.text((x, y), "A", font=font, fill=INK)
    return image.resize((size, size), Image.Resampling.LANCZOS)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "frontend" / "public" / "icons"
    out.mkdir(parents=True, exist_ok=True)
    icons = {
        # "any": the rounded square itself, like the header (17px letter in a 31px mark).
        "icon-192.png": draw_icon(192, full_bleed=False, letter_height=0.42),
        "icon-512.png": draw_icon(512, full_bleed=False, letter_height=0.42),
        # "maskable": Android crops to its own shape; keep the A inside the central safe circle.
        "icon-maskable-192.png": draw_icon(192, full_bleed=True, letter_height=0.34),
        "icon-maskable-512.png": draw_icon(512, full_bleed=True, letter_height=0.34),
        # iOS rounds the corners itself and shows transparency as black.
        "apple-touch-icon.png": draw_icon(180, full_bleed=True, letter_height=0.42),
        "favicon-32.png": draw_icon(32, full_bleed=False, letter_height=0.5),
    }
    for name, image in icons.items():
        if image.getpixel((0, 0))[3] == 255:  # opaque everywhere: smaller file without the alpha channel
            image = image.convert("RGB")
        image.save(out / name, optimize=True)
        print(f"{out / name}  {image.width}x{image.height}")


if __name__ == "__main__":
    main()
