"""Compose the highlight renders (render_highlights.py) into GIFs. Needs Pillow + numpy.

  python3 make_highlights.py -> docs/media/hl_<name>.gif (one per moment) + docs/media/highlights.gif (all, smaller)
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from make_gifs import font

LAB = Path(__file__).resolve().parent
SRC = LAB / "runs/media"
DST = LAB.parent / "docs/media"
DST.mkdir(parents=True, exist_ok=True)


def caption(frame, title, sub, t, exit_t, scale=1.0):
    img = Image.fromarray(frame)
    if scale != 1.0:
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    band = int(58 * scale)
    canvas = Image.new("RGB", (img.width, img.height + band), (20, 26, 23))
    canvas.paste(img, (0, band))
    d = ImageDraw.Draw(canvas)
    d.text((int(10 * scale), int(6 * scale)), title, font=font(int(19 * scale), True), fill=(255, 255, 255))
    d.text((int(10 * scale), int(31 * scale)), sub, font=font(int(13 * scale)), fill=(205, 220, 212))
    tag = f"t = {t:4.1f} s"
    if exit_t is not None and t >= exit_t:
        tag += "  ·  RING-OUT"
    d.text((img.width - int(225 * scale), band + int(8 * scale)), tag, font=font(int(14 * scale), True),
           fill=(255, 214, 90) if exit_t is not None and t >= exit_t else (255, 255, 255))
    d.text((int(10 * scale), canvas.height - int(22 * scale)), "green: our duck (prone-pc2-push)",
           font=font(int(12 * scale)), fill=(230, 240, 235))
    return canvas


def save_gif(frames, path, fps):
    q = [f.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=int(1000 / fps), loop=0, optimize=True)
    return path.stat().st_size // 1024


def main():
    meta = json.loads((SRC / "highlights.json").read_text())
    allf = []
    for c in meta["clips"]:
        arr = np.load(SRC / c["file"])
        frames = [caption(f, c["title"], c["sub"], t, c["exit"]) for f, t in zip(arr, c["times"])]
        frames += [frames[-1]] * 10  # hold the last frame
        kb = save_gif(frames, DST / f"hl_{c['name']}.gif", meta["fps"])
        print(f"hl_{c['name']}.gif {kb} KB")
        small = [caption(f, c["title"], c["sub"], t, c["exit"], scale=0.7) for f, t in zip(arr[::2], c["times"][::2])]
        allf += small + [small[-1]] * 6
    kb = save_gif(allf, DST / "highlights.gif", meta["fps"] / 2)
    print(f"highlights.gif {kb} KB, {len(allf)} frames")


if __name__ == "__main__":
    main()
