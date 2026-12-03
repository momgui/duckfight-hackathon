"""Compose render_evolution2.py clips: left column crawl speed, right column spin speed (base on top,
final below), plus a base-vs-final bar chart. Needs Pillow + numpy.

  python3 make_gifs2.py -> docs/media/evolution.gif, docs/media/evolution_chart.png
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from make_gifs import font

LAB = Path(__file__).resolve().parent
SRC = LAB / "runs/media"
DST = LAB.parent / "docs/media"
INK, MUTED, BASE, FINAL, BG = (29, 35, 32), (93, 103, 98), (181, 69, 47), (31, 122, 92), (243, 244, 241)


def tile_label(img, title, value, colour):
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, 0, img.width, 44], fill=(0, 0, 0, 155))
    d.rectangle([0, 0, 6, 44], fill=colour + (255,))
    d.text((14, 4), title, font=font(16, True), fill=(255, 255, 255))
    d.text((14, 25), value, font=font(13), fill=(225, 235, 230))


def main():
    meta = json.loads((SRC / "evo2.json").read_text())
    T = meta["tiles"]
    clips = {k: np.load(SRC / f"evo2_{k}.npy") for k in ("crawl_base", "crawl_best", "spin_base", "spin_best")}
    n = max(len(v) for v in clips.values())
    w, h, fps = meta["w"], meta["h"], meta["fps"]
    head, col = 50, 30
    frames = []
    for i in range(n):
        canvas = Image.new("RGB", (2 * w, head + col + 2 * h), BG)
        d = ImageDraw.Draw(canvas)
        d.text((12, 8), "Evolutionary search: base module vs final module (real 30 s clock)", font=font(17, True), fill=INK)
        d.text((12, 30), "top: before optimisation  ·  bottom: last generation", font=font(13), fill=MUTED)
        d.text((12, head + 6), "CRAWL SPEED (straight ahead)", font=font(14, True), fill=INK)
        d.text((w + 12, head + 6), "SPIN SPEED (from the fight pose)", font=font(14, True), fill=INK)
        for k, (key, x, y) in enumerate((("crawl_base", 0, 0), ("crawl_best", 0, 1), ("spin_base", 1, 0), ("spin_best", 1, 1))):
            arr = clips[key]
            img = Image.fromarray(arr[min(i, len(arr) - 1)])
            final = key.endswith("best")
            colour = FINAL if final else BASE
            if key.startswith("crawl"):
                title = ("Last generation" if final else "Base bot")
                value = f"{T[key]['speed_cm_s']:.0f} cm/s  ·  {T[key]['travel_m']:.2f} m in 5 s"
            else:
                t = T[key]["t0"] + min(i, len(arr) - 1) / fps
                turns = T[key]["turns"][min(i, len(arr) - 1)]
                phase = "pivoting" if 3.0 <= t < 7.0 else ("crawling into the fight pose" if t < 3.0 else "pivot done")
                title = ("Last generation" if final else "Base pivot")
                value = f"{T[key]['rate']:.2f} turn/s  ·  {turns:.1f} turns  ·  {phase}"
            tile_label(img, title, value, colour)
            canvas.paste(img, (x * w, head + col + y * h))
        frames.append(canvas.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    frames += [frames[-1]] * 8
    out = DST / "evolution.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
    print(out, out.stat().st_size // 1024, "KB")

    # base vs final bar chart, two panels
    Wc, Hc = 760, 330
    img = Image.new("RGB", (Wc, Hc), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((12, 10), "Base vs last generation", font=font(17, True), fill=INK)
    panels = [("Crawl speed (cm/s)", T["crawl_base"]["speed_cm_s"], T["crawl_best"]["speed_cm_s"], None, "{:.0f}"),
              ("Spin speed (turn/s)", T["spin_base"]["rate"], T["spin_best"]["rate"], None, "{:.2f}")]
    for p, (name, b, f, top, fmt) in enumerate(panels):
        top = 1.15 * max(b, f)
        x0 = 40 + p * 370
        base_y, plot_h = Hc - 50, Hc - 130
        d.text((x0, 44), name, font=font(15, True), fill=INK)
        d.line([x0, base_y, x0 + 300, base_y], fill=(200, 205, 200), width=1)
        for j, (lab, val, colour) in enumerate((("base", b, BASE), ("last generation", f, FINAL))):
            bx = x0 + 40 + j * 140
            bh = max(2, val / top * plot_h)
            d.rectangle([bx, base_y - bh, bx + 90, base_y], fill=colour)
            d.text((bx + 8, base_y - bh - 22), fmt.format(val), font=font(16, True), fill=INK)
            d.text((bx, base_y + 8), lab, font=font(13), fill=MUTED)
        d.text((x0 + 200, 40), f"×{f / max(b, 1e-9):.0f}", font=font(20, True), fill=FINAL)
    out2 = DST / "evolution_chart.png"
    img.save(out2)
    print(out2)


if __name__ == "__main__":
    main()
