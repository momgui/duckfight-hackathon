"""Compose the rendered clips (render_evolution.py) into README media. Needs Pillow + numpy.

  python3 make_gifs.py   -> docs/media/crawl_evolution.gif, docs/media/crawl_speed_curve.png
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

LAB = Path(__file__).resolve().parent
SRC = LAB / "runs/media"
DST = LAB.parent / "docs/media"
DST.mkdir(parents=True, exist_ok=True)

INK, MUTED, ACCENT, BG = (29, 35, 32), (93, 103, 98), (31, 122, 92), (243, 244, 241)


def font(size, bold=False):
    for f in (["/System/Library/Fonts/Supplemental/Arial Bold.ttf"] if bold else []) + [
            "/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf"]:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def label(img, text, sub):
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, 0, img.width, 44], fill=(0, 0, 0, 150))
    d.text((10, 5), text, font=font(17, True), fill=(255, 255, 255))
    d.text((10, 25), sub, font=font(13), fill=(225, 235, 230))


def main():
    meta = json.loads((SRC / "meta.json").read_text())
    clips = [(c, np.load(SRC / c["file"])) for c in meta["clips"]]
    n = min(len(f) for _, f in clips)
    w, h = meta["w"], meta["h"]
    head = 52
    frames = []
    for i in range(n):
        canvas = Image.new("RGB", (2 * w, 2 * h + head), BG)
        d = ImageDraw.Draw(canvas)
        d.text((12, 8), "CEM speed search: best crawl of each generation (real 30 s clock)", font=font(17, True), fill=INK)
        d.text((12, 30), f"t = {i / meta['fps']:.1f} s  ·  first second = fall into the fight pose, then the learned crawl",
                font=font(13), fill=MUTED)
        for k, (c, f) in enumerate(clips):
            tile = Image.fromarray(f[i])
            title = "Base bot (before optimisation)" if c["gen"] == "base" else f"Generation {c['gen']}"
            label(tile, title, f"{c['speed_cm_s']:.0f} cm/s straight ahead")
            canvas.paste(tile, ((k % 2) * w, head + (k // 2) * h))
        frames.append(canvas.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    out = DST / "crawl_evolution.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / meta["fps"]), loop=0, optimize=True)
    print(out, out.stat().st_size // 1024, "KB,", len(frames), "frames")

    # speed curve
    curve = [v * 100 for v in meta["curve"]]
    W, H, L, R, T, B = 760, 360, 64, 20, 46, 46
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    lo, hi = 0, max(60, max(curve) + 5)
    X = lambda i: L + i / (len(curve) - 1) * (W - L - R)
    Y = lambda v: T + (1 - (v - lo) / (hi - lo)) * (H - T - B)
    for v in range(0, int(hi) + 1, 10):
        d.line([L, Y(v), W - R, Y(v)], fill=(225, 228, 224))
        d.text((L - 34, Y(v) - 8), f"{v}", font=font(13), fill=MUTED)
    for i in range(0, len(curve), 10):
        d.text((X(i) - 6, H - B + 8), f"{i}", font=font(13), fill=MUTED)
    d.text((W // 2 - 40, H - 22), "generation", font=font(13), fill=MUTED)
    d.text((8, 10), "Crawl speed straight ahead (cm/s, penalties included) per generation", font=font(16, True), fill=INK)
    if "base" in meta:
        yb = Y(meta["base"]["speed_cm_s"])
        for x0 in range(L, W - R, 14):
            d.line([x0, yb, min(x0 + 7, W - R), yb], fill=(181, 69, 47), width=2)
        d.text((L + 6, yb - 20), f"base bot: {meta['base']['speed_cm_s']:.0f} cm/s", font=font(13, True), fill=(181, 69, 47))
    pts = [(X(i), Y(v)) for i, v in enumerate(curve)]
    d.line(pts, fill=ACCENT, width=3)
    for c in meta["clips"]:
        if c["gen"] == "base":
            continue
        x, y = X(c["gen"]), Y(curve[c["gen"]])
        d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=ACCENT, outline=(255, 255, 255), width=2)
        d.text((x - 14, y - 26), f"{curve[c['gen']]:.0f}", font=font(13, True), fill=INK)
    out2 = DST / "crawl_speed_curve.png"
    img.save(out2)
    print(out2)


if __name__ == "__main__":
    main()
