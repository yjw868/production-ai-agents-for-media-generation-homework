"""Write a greeting on each generated card (Sana can't draw lettering well).

    uv run wk1/add_greeting.py                       # "Merry Christmas", 768px JPG
    uv run wk1/add_greeting.py "Happy Holidays, Anna!"
    uv run wk1/add_greeting.py --format png --max-size 0   # full-size lossless

Reads runs/christmas/card-*.png, writes runs/christmas/final/card-*.<format>.
This step runs on your laptop, not the GPU, so it is not part of the cost.
"""

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "runs" / "christmas"
DST = SRC / "final"

FONT_CANDIDATES = [
    "DejaVuSerif-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",  # macOS
    "C:/Windows/Fonts/georgiab.ttf",  # Windows
]


def load_font(size):
    for name in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("text", nargs="?", default="Merry Christmas")
    p.add_argument(
        "--format",
        choices=["png", "jpg", "webp"],
        default="jpg",
        help="output format; png is lossless but ~10x larger (default: jpg)",
    )
    p.add_argument(
        "--quality", type=int, default=80, help="jpg/webp quality 1-100 (default: 80)"
    )
    p.add_argument(
        "--max-size",
        type=int,
        default=768,
        help="downscale so the longest side is at most this many px; 0 = keep "
        "original size (default: 768)",
    )
    return p.parse_args()


def save(img, path, fmt, quality):
    if fmt == "png":
        img.save(path, optimize=True)
    elif fmt == "jpg":
        img.save(path, "JPEG", quality=quality, optimize=True, progressive=True)
    else:
        img.save(path, "WEBP", quality=quality, method=6)


def main():
    args = parse_args()
    cards = sorted(SRC.glob("card-*.png"))
    if not cards:
        sys.exit(f"No cards in {SRC}. Run wk1/christmas_cards.py first.")
    DST.mkdir(exist_ok=True)
    for path in cards:
        img = Image.open(path).convert("RGBA")
        if args.max_size:
            img.thumbnail((args.max_size, args.max_size), Image.Resampling.LANCZOS)
        w, h = img.size
        font = load_font(int(h * 0.08))
        band = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(band)
        draw.rectangle([0, int(h * 0.82), w, h], fill=(120, 0, 0, 170))
        box = draw.textbbox((0, 0), args.text, font=font)
        x = (w - (box[2] - box[0])) / 2
        y = h * 0.91 - (box[3] - box[1]) / 2 - box[1]
        draw.text(
            (x, y),
            args.text,
            font=font,
            fill=(255, 245, 220, 255),
            stroke_width=2,
            stroke_fill=(60, 0, 0, 255),
        )
        out = DST / f"{path.stem}.{args.format}"
        save(
            Image.alpha_composite(img, band).convert("RGB"),
            out,
            args.format,
            args.quality,
        )
        print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
