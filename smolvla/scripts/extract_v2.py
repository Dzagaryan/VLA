"""Stage 1 for the two-camera data: read each session once from the NAS, keep wrist (D405) and external (D435)
color at 640x360, frame times, motion.csv and the object name taken from the folder.

Sources (read only):
  fish_2_cam/fish_2_cam/session_*            -> object "fish"   (one fish, two plates)
  fish_2_cam_more_things/{fish,hru,kukuruz}/ -> object fish / pig / corn (three objects on the table)
Writes /storage/fish_vla/extracted_v2/<group>__<session>.npz with
  wrist_rgb, wrist_t_ns, ext_rgb, ext_t_ns, motion, motion_cols, motion_t_ns, manifest, group, object
usage (inside amir_nas_gpu): python3 scripts/extract_v2.py --workers 6
"""
import argparse, glob, os, sqlite3, sys, time, traceback
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_sessions import OWNER, meta_fields, parse_image, yuyv_to_rgb_half

BASE = "/nas/Manipulator/Dataset"
OUT = "/storage/fish_vla/extracted_v2"
GROUPS = {"fish_2_cam/fish_2_cam": ("fish2cam", "fish"),
          "fish_2_cam_more_things/fish": ("more_fish", "fish"),
          "fish_2_cam_more_things/hru": ("more_pig", "pig"),
          "fish_2_cam_more_things/kukuruz": ("more_corn", "corn")}


def read_cam(path):
    c = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    topics = {n: i for i, n in c.execute("select id, name from topics")}
    img_t = next(i for n, i in topics.items() if n.endswith("Color_0/image/data"))
    meta_t = next(i for n, i in topics.items() if n.endswith("Color_0/image/metadata"))
    metas = {ts: meta_fields(d) for ts, d in c.execute("select timestamp, data from messages where topic_id=?", (meta_t,))}
    rgb, t = [], []
    for ts, d in c.execute("select timestamp, data from messages where topic_id=? order by timestamp", (img_t,)):
        m = metas.get(ts)
        if not m or "timestamp" not in m:
            continue
        h, w, enc, data = parse_image(bytes(d))
        if enc != "YUYV":
            raise ValueError(f"unexpected encoding {enc}")
        rgb.append(yuyv_to_rgb_half(data, h, w)); t.append(int(round(float(m["timestamp"]) * 1e6)))
    return (np.stack(rgb) if rgb else np.zeros((0, 360, 640, 3), np.uint8)), np.array(t, np.int64)


def one(job):
    src, group, obj = job
    name = f"{group}__{os.path.basename(src)}"
    out = os.path.join(OUT, name + ".npz")
    if os.path.exists(out):
        return name, "skip (exists)"
    try:
        t0 = time.time()
        wr, wt = read_cam(f"{src}/d405.db3")
        er, et = read_cam(f"{src}/d435.db3")
        import csv
        with open(f"{src}/motion.csv") as f:
            r = csv.reader(f); header = next(r); rows = list(r)
        motion_t = np.array([int(x[0]) for x in rows], np.int64)
        motion = np.array([[float(v) for v in x[1:]] for x in rows], np.float64)
        tmp = out + ".tmp.npz"
        np.savez(tmp, wrist_rgb=wr, wrist_t_ns=wt, ext_rgb=er, ext_t_ns=et, motion=motion,
                 motion_cols=np.array(header[1:]), motion_t_ns=motion_t,
                 manifest=np.array(open(f"{src}/manifest.json").read()), group=np.array(group), object=np.array(obj))
        os.replace(tmp, out); os.chown(out, *OWNER)
        return name, f"ok wrist {len(wr)} ext {len(er)} motion {len(rows)} {time.time() - t0:.0f}s"
    except Exception:
        return name, "ERROR " + traceback.format_exc().replace("\n", " | ")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); os.chown(OUT, *OWNER)
    jobs = []
    for rel, (group, obj) in GROUPS.items():
        for s in sorted(glob.glob(f"{BASE}/{rel}/session_*")):
            jobs.append((s, group, obj))
    if a.limit:
        jobs = jobs[:a.limit]
    print(len(jobs), "sessions ->", OUT, flush=True)
    with Pool(a.workers) as p:
        for name, msg in p.imap_unordered(one, jobs):
            print(time.strftime("%H:%M:%S"), name, msg, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
