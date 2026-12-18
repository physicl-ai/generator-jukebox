"""A labelled mosaic of images: the reference photo first, then renders of the reconstruction and its variations.

    python mosaic.py OUT.png [--cols 3] [--width 640] IMAGE[=LABEL] [IMAGE[=LABEL] ...]

Each image is scaled to the same width, keeps its proportions, and gets its label (default: its file name) on a white
band above it. Transparent renders are put on a light grey background. Needs Pillow (pip install pillow).
Renders of a saved stage: tools/stage_checks/render_stage.py STAGE.usda OUT_PREFIX eevee (Blender's bpy).
"""
import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("images", nargs="+")
ap.add_argument("--cols", type=int, default=3)
ap.add_argument("--width", type=int, default=640)
a = ap.parse_args()

try:
    font = ImageFont.truetype("DejaVuSans.ttf", 20)
except OSError:
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
    except OSError:
        font = ImageFont.load_default()

BAND = 34
tiles = []
for spec in a.images:
    path, _, label = spec.partition("=")
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (238, 239, 241, 255))
    bg.alpha_composite(im)
    im = bg.convert("RGB")
    im = im.resize((a.width, round(im.height * a.width / im.width)))
    tile = Image.new("RGB", (a.width, im.height + BAND), (255, 255, 255))
    tile.paste(im, (0, BAND))
    ImageDraw.Draw(tile).text((10, 6), label or Path(path).stem, fill=(20, 20, 20), font=font)
    tiles.append(tile)

cols = min(a.cols, len(tiles))
rows = math.ceil(len(tiles) / cols)
h = max(t.height for t in tiles)
out = Image.new("RGB", (cols * a.width, rows * h), (255, 255, 255))
for i, t in enumerate(tiles):
    out.paste(t, ((i % cols) * a.width, (i // cols) * h))
out.save(a.out)
print(f"{a.out}: {len(tiles)} images, {cols} x {rows}")
