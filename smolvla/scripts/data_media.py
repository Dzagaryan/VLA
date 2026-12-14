"""Deck media from the things_v2 dataset: a labelled grid of example frames (one episode per group, wrist and external camera
at the start, before the grasp and at the release) and a side-by-side clip (wrist | external) of one episode.
run from /storage/fish_vla on CPU: DATASET_ROOT=... venv/bin/python scripts/data_media.py"""
import json, os, sys
from fractions import Fraction

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frame_cache

frame_cache.patch()
from plan_video import open_writer

ROOT = os.environ.get("DATASET_ROOT", "/storage/fish_vla/lerobot/things_v2")
FONT = "/storage/fish_vla/venv/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf"
BG, INK, INK2 = (246, 244, 239), (23, 33, 43), (79, 89, 102)


def img(x, bright=0.5):
    x = x.permute(1, 2, 0).numpy()
    return Image.fromarray((np.clip(x * (bright / max(x.mean(), 1e-3)), 0, 1) * 255).astype(np.uint8))


def main():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    rep = {r["episode"]: r for r in json.load(open(f"{ROOT}/build_report.json"))}
    sp = json.load(open(f"{ROOT}/splits.json"))
    ds = LeRobotDataset("local/things_v2", root=ROOT, video_backend="pyav")
    start = {e: int(ds.meta.episodes[e]["dataset_from_index"]) for e in rep}
    f = lambda s: ImageFont.truetype(FONT, s)
    # grid: rows = groups, columns = (start, grasp, release) x (wrist, external)
    pick = {}
    for e in sp["val"]:
        pick.setdefault(rep[e]["group"], e)
    groups = [("fish2cam", "fish, plate in one of two places"), ("more_fish", "three objects, the fish is taken"),
              ("more_pig", "three objects, the pig is taken"), ("more_corn", "three objects, the corn is taken")]
    tw, th = 336, 189; lw = 300; pad = 10; top = 40
    W = lw + 6 * (tw + pad); H = top + 4 * (th + pad)
    can = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(can)
    heads = ["start, wrist", "start, external", "grasp, wrist", "grasp, external", "release, wrist", "release, external"]
    for j, h in enumerate(heads):
        d.text((lw + j * (tw + pad) + tw // 2, 12), h, font=f(18), fill=INK2, anchor="mt")
    for i, (g, lab) in enumerate(groups):
        e = pick[g]; r = rep[e]; y = top + i * (th + pad)
        d.text((10, y + th // 2 - 24), g, font=f(22), fill=INK)
        d.text((10, y + th // 2 + 6), lab, font=f(15), fill=INK2)
        for k, t in enumerate((5, r["grasp_tick"], r["release_tick"])):
            it = ds[start[e] + min(t, r["frames"] - 1)]
            for c, key in enumerate(("observation.images.wrist", "observation.images.ext")):
                can.paste(img(it[key]).resize((tw, th), Image.BICUBIC), (lw + (2 * k + c) * (tw + pad), y))
    can.save("viz/en_data_grid.jpg", quality=90); print("grid", W, H, pick)
    if os.environ.get("CLIP_ONLY") is None and os.environ.get("GRID_ONLY"): return
    # clip: one three-object validation episode, wrist | external, real time
    e = pick["more_pig"]; r = rep[e]
    Wc, Hc = 1600, 500
    out, st = open_writer("viz/vid_raw_en.mp4", Wc, Hc, Fraction(30))
    for t in range(r["frames"]):
        it = ds[start[e] + t]; can = Image.new("RGB", (Wc, Hc), BG); d = ImageDraw.Draw(can)
        can.paste(img(it["observation.images.wrist"], 0.45).resize((784, 441), Image.BICUBIC), (8, 50))
        can.paste(img(it["observation.images.ext"]).resize((784, 441), Image.BICUBIC), (808, 50))
        d.text((12, 14), "wrist camera (RealSense D405)", font=f(24), fill=INK)
        d.text((812, 14), "external camera (RealSense D435)", font=f(24), fill=INK)
        d.text((Wc - 12, 14), f"validation episode {e} · t = {t / 30:4.1f} s", font=f(20), fill=INK2, anchor="ra")
        fr = np.asarray(can)
        for pk in st.encode(__import__("av").VideoFrame.from_ndarray(fr, format="rgb24")): out.mux(pk)
        if t == r["grasp_tick"] - 20: Image.fromarray(fr).save("viz/vid_raw_en_still.jpg", quality=90)
    for pk in st.encode(): out.mux(pk)
    out.close(); print("clip", e, r["frames"])


if __name__ == "__main__":
    main()
