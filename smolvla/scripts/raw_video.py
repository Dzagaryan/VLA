"""Side-by-side video of one raw session straight from the NAS: D405 (wrist) | D435.
Frames are aligned on the D435 timeline (the D405 shows its latest frame at that time).
usage (inside amir_nas_gpu): venv/bin/python scripts/raw_video.py session_20261212_103300 viz/raw_103300.mp4
"""
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_sessions import SRC, meta_fields, parse_image, yuyv_to_rgb_half
import sqlite3


def read(session, cam):
    c = sqlite3.connect(f"file:{SRC}/{session}/{cam}.db3?mode=ro&immutable=1", uri=True)
    topics = {n: i for i, n in c.execute("select id, name from topics")}
    img_t = next(i for n, i in topics.items() if n.endswith("Color_0/image/data"))
    meta_t = next(i for n, i in topics.items() if n.endswith("Color_0/image/metadata"))
    metas = {ts: meta_fields(d) for ts, d in c.execute(
        "select timestamp, data from messages where topic_id=?", (meta_t,))}
    t, rgb = [], []
    for ts, d in c.execute("select timestamp, data from messages where topic_id=? order by timestamp", (img_t,)):
        m = metas.get(ts)
        if not m or "timestamp" not in m:
            continue
        h, w, enc, data = parse_image(bytes(d))
        t.append(float(m["timestamp"])); rgb.append(yuyv_to_rgb_half(data, h, w))
    return np.array(t), rgb


def main():
    import av
    session, out_path = sys.argv[1], sys.argv[2]
    t5, f5 = read(session, "d405")
    t4, f4 = read(session, "d435")
    out = av.open(out_path, "w")
    for codec in ("libx264", "h264", "mpeg4"):
        try:
            s = out.add_stream(codec, rate=30); break
        except Exception:
            continue
    h, w = f4[0].shape[:2]
    s.width, s.height, s.pix_fmt = 2 * w, h, "yuv420p"
    if codec == "mpeg4":
        s.bit_rate = 6_000_000
    for i, t in enumerate(t4):
        j = max(0, np.searchsorted(t5, t, side="right") - 1)
        frame = np.concatenate([f5[j], f4[i]], 1)
        for p in s.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            out.mux(p)
    for p in s.encode():
        out.mux(p)
    out.close()
    print("saved", out_path, len(t4), "frames, codec", codec, "| left D405 wrist, right D435")


if __name__ == "__main__":
    main()
