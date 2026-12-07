"""Write a greeting on each generated card (Sana can't draw lettering well).

    uv run wk1/add_greeting.py                       # "Merry Christmas"
    uv run wk1/add_greeting.py "Happy Holidays, Anna!"

Reads runs/christmas/card-*.png, writes runs/christmas/final/card-*.png.
This step runs on your laptop, not the GPU, so it is not part of the cost.
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "runs" / "christmas"
DST = SRC / "final"
TEXT = sys.argv[1] if len(sys.argv) > 1 else "Merry Christmas"

FONT_CANDIDATES = [
    "DejaVuSerif-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",  # macOS
    "C:/Windows/Fonts/georgiab.ttf",                         # Windows
]


def load_font(size):
    for name in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def main():
    cards = sorted(SRC.glob("card-*.png"))
    if not cards:
        sys.exit(f"No cards in {SRC}. Run wk1/christmas_cards.py first.")
    DST.mkdir(exist_ok=True)
    for path in cards:
        img = Image.open(path).convert("RGBA")
        w, h = img.size
        font = load_font(int(h * 0.08))
        band = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(band)
        draw.rectangle([0, int(h * 0.82), w, h], fill=(120, 0, 0, 170))
        box = draw.textbbox((0, 0), TEXT, font=font)
        x = (w - (box[2] - box[0])) / 2
        y = h * 0.91 - (box[3] - box[1]) / 2 - box[1]
        draw.text((x, y), TEXT, font=font, fill=(255, 245, 220, 255),
                  stroke_width=2, stroke_fill=(60, 0, 0, 255))
        Image.alpha_composite(img, band).convert("RGB").save(DST / path.name)
        print(f"wrote {DST / path.name}")


if __name__ == "__main__":
    main()
