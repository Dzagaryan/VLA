"""Stage 1: read each session once from the NAS, keep only what a VLA needs.

Runs inside the container amir_nas_gpu. Reads /nas (read-only), writes /storage/fish_vla.

Per session it writes <out>/<session>.npz with:
  rgb          uint8 [N, 360, 640, 3]  D405 (wrist) color, YUYV -> RGB, half resolution
  t_ns         int64 [N]   frame time, host clock (RealSense "Global Time"), same clock as motion.csv
  frame_counter int64 [N]  camera frame counter (gaps = dropped frames)
  exposure_us  int64 [N]
  motion       float64 [M, K]  all numeric columns of motion.csv except epoch_ns
  motion_cols  str [K]
  motion_t_ns  int64 [M]  motion.csv epoch_ns
  manifest     str        manifest.json as text
D435 is skipped: it looks at the ceiling in every session. Depth is skipped too.
Frame times come from the per-frame metadata messages in the bag, not from d405_color.csv:
the CSV has duplicated rows and a different row count than the bag.
"""
import argparse, csv, glob, json, os, re, sqlite3, struct, sys, time, traceback
from multiprocessing import Pool

import numpy as np

SRC = os.environ.get("EXTRACT_SRC", "/nas/Manipulator/Dataset/fish_anton_artem")
OUT = os.environ.get("EXTRACT_OUT", "/storage/fish_vla/extracted")
OWNER = (4200401, 4200401)  # host user amir.sadreev, so files can be removed outside the container


def zstd(b):
    if b[:4] == b"(\xb5/\xfd":
        import zstandard
        return zstandard.ZstdDecompressor().decompressobj().decompress(b)
    return b


def parse_image(b):
    """sensor_msgs/Image in CDR (little endian) -> h, w, encoding, data bytes."""
    b = zstd(b)
    o = 4

    def u32():
        nonlocal o
        o += (-(o - 4)) % 4
        v = struct.unpack_from("<I", b, o)[0]
        o += 4
        return v

    def string():
        nonlocal o
        n = u32()
        v = b[o:o + n - 1].decode()
        o += n
        return v

    u32(); u32(); string()  # stamp, frame_id
    h, w = u32(), u32()
    enc = string()
    o += 1  # is_bigendian
    u32()  # step
    n = u32()
    return h, w, enc, b[o:o + n]


def yuyv_to_rgb_half(data, h, w):
    a = np.frombuffer(data, np.uint8).reshape(h, w // 2, 4)
    a = a[::2].astype(np.float32)  # every second row
    y = a[..., 0]  # one luma per pixel pair -> half width
    u = a[..., 1] - 128.0
    v = a[..., 3] - 128.0
    rgb = np.stack([y + 1.402 * v, y - 0.344 * u - 0.714 * v, y + 1.772 * u], -1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def meta_fields(b):
    s = zstd(bytes(b))[8:].split(b"\0")[0].decode(errors="replace")
    return dict(kv.split("=", 1) for kv in s.split(";") if "=" in kv)


def chown_tree(path):
    os.chown(path, *OWNER)


def one(session_dir):
    name = os.path.basename(session_dir)
    out = os.path.join(OUT, name + ".npz")
    if os.path.exists(out):
        return name, "skip (exists)"
    t0 = time.time()
    c = sqlite3.connect(f"file:{session_dir}/d405.db3?mode=ro&immutable=1", uri=True)
    topics = {n: i for i, n in c.execute("select id, name from topics")}
    img_t = next(i for n, i in topics.items() if n.endswith("Color_0/image/data"))
    meta_t = next(i for n, i in topics.items() if n.endswith("Color_0/image/metadata"))
    metas = {ts: meta_fields(d) for ts, d in c.execute(
        "select timestamp, data from messages where topic_id=? order by timestamp", (meta_t,))}
    rgb, t_ns, fc, ex = [], [], [], []
    for ts, d in c.execute("select timestamp, data from messages where topic_id=? order by timestamp", (img_t,)):
        m = metas.get(ts)
        if m is None or "timestamp" not in m:
            continue
        h, w, enc, data = parse_image(bytes(d))
        if enc != "YUYV":
            raise ValueError(f"unexpected encoding {enc}")
        rgb.append(yuyv_to_rgb_half(data, h, w))
        t_ns.append(int(round(float(m["timestamp"]) * 1e6)))
        fc.append(int(m.get("Frame Counter", -1)))
        ex.append(int(m.get("Actual Exposure", -1)))
    if not rgb:
        return name, "EMPTY d405 color"

    with open(os.path.join(session_dir, "motion.csv")) as f:
        r = csv.reader(f)
        header = next(r)
        rows = list(r)
    motion_t = np.array([int(x[0]) for x in rows], np.int64)
    cols = header[1:]
    motion = np.array([[float(v) for v in x[1:]] for x in rows], np.float64)
    manifest = open(os.path.join(session_dir, "manifest.json")).read()

    tmp = out + ".tmp.npz"
    np.savez(tmp, rgb=np.stack(rgb), t_ns=np.array(t_ns, np.int64), frame_counter=np.array(fc, np.int64),
             exposure_us=np.array(ex, np.int64), motion=motion, motion_cols=np.array(cols),
             motion_t_ns=motion_t, manifest=np.array(manifest))
    os.replace(tmp, out)
    chown_tree(out)
    return name, f"ok {len(rgb)} frames, {len(rows)} motion rows, {time.time() - t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="only the first N sessions (for a test run)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    sessions = sorted(d for d in glob.glob(SRC + "/session_*") if re.search(r"session_\d{8}_\d{6}$", d))
    if a.limit:
        sessions = sessions[:a.limit]
    print(f"{len(sessions)} sessions -> {OUT}", flush=True)

    with Pool(a.workers) as p:
        for name, msg in p.imap_unordered(run_safe, sessions):
            print(f"{time.strftime('%H:%M:%S')} {name}: {msg}", flush=True)
    chown_tree(OUT)
    print("done", flush=True)


def run_safe(d):
    try:
        return one(d)
    except Exception:
        return os.path.basename(d), "ERROR " + traceback.format_exc().replace("\n", " | ")


if __name__ == "__main__":
    main()
