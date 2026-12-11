import argparse
import csv
import json
import random
import shutil
import sqlite3
import struct
from bisect import bisect_right
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import cv2
import numpy as np


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def decode_yuyv(blob, width, height):
    """Read little-endian ROS 2 sensor_msgs/Image with CDR alignment."""
    if blob[:2] != b"\x00\x01":
        raise ValueError("Expected uncompressed little-endian CDR in D405 bag")
    frame_id_size, = struct.unpack_from("<I", blob, 12)
    pos = (16 + frame_id_size + 3) & ~3
    h, w, encoding_size = struct.unpack_from("<III", blob, pos)
    pos += 12
    encoding = blob[pos:pos + encoding_size].rstrip(b"\0")
    pos = (pos + encoding_size + 1 + 3) & ~3
    stride, size = struct.unpack_from("<II", blob, pos)
    start = pos + 8
    if ((w, h) != (width, height) or encoding != b"YUYV" or w % 2
            or stride < w * 2 or size != h * stride or len(blob) < start + size):
        raise ValueError("Invalid dimensions or unsupported image format (expected YUYV)")
    rows = np.frombuffer(blob, np.uint8, count=size, offset=start).reshape(h, stride)
    return cv2.cvtColor(rows[:, :2*w].reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2)


def color_frames(session, manifest):
    rows = read_csv(session / "d405_color.csv")
    csv_counts = Counter(int(row["frame_number"]) for row in rows)
    by_number = {int(row["frame_number"]): row for row in rows}

    bag = session / manifest["camera.d405.bag"]
    print(f"{session.name}: reading D405 metadata from {bag}", flush=True)
    with closing(sqlite3.connect(bag.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        def topic(suffix):
            (topic_id,), = db.execute("SELECT id FROM topics WHERE name LIKE ?",
                                      ("%/Color_0/image/" + suffix,)).fetchall()
            return topic_id

        metadata = {}
        for ts, blob in db.execute("SELECT timestamp, data FROM messages WHERE topic_id=?", (topic("metadata"),)):
            length, = struct.unpack_from("<I", blob, 4)
            fields = dict(s.split("=", 1) for s in blob[8:8+length].rstrip(b"\0").decode().split(";") if "=" in s)
            # Multiple metadata messages at the same timestamp are ambiguous.
            number = fields.get("Frame number")
            metadata[ts] = int(number) if number is not None and ts not in metadata else None
        previous = 0
        # Sort only row IDs/timestamps, never the multi-megabyte payloads.
        ids = db.execute("SELECT id, timestamp FROM messages WHERE topic_id=? ORDER BY timestamp",
                         (topic("data"),)).fetchall()
        print(f"{session.name}: processing {len(ids)} D405 images", flush=True)
        image_counts = Counter(metadata.get(ts) for _, ts in ids)
        skipped = Counter()
        matched = 0
        next_update = monotonic() + 15
        for i, (row_id, ts) in enumerate(ids):
            if monotonic() >= next_update:
                print(f"{session.name}: processed {i}/{len(ids)} D405 images", flush=True)
                next_update = monotonic() + 15
            number = metadata.get(ts)
            if number is None:
                skipped["missing or ambiguous metadata"] += 1
                continue
            if number not in by_number:
                skipped["frame number absent from CSV"] += 1
                continue
            if image_counts[number] != 1 or csv_counts[number] != 1:
                skipped["ambiguous frame number"] += 1
                continue
            row = by_number[number]
            if row["domain"] != "Global Time" or row["format"] != "YUYV":
                raise ValueError(f"{session}: expected Global Time and YUYV")
            t = int(row["sensor_ts_us"]) * 1000
            if t <= previous:
                raise ValueError(f"{session}: non-monotonic camera clock")
            previous = t
            matched += 1
            yield t, row, row_id, db
        details = ", ".join(f"{reason}: {count}" for reason, count in skipped.items())
        print(f"{session.name}: D405 matched {matched}/{len(ids)} images; "
              f"unmatched CSV rows: {len(rows) - matched}" + (f"; {details}" if details else ""))


class Signal:
    def __init__(self, rows, timestamp, fields):
        samples = {int(r[timestamp]): [int(r[f]) for f in fields]
                   for r in rows if int(r[timestamp]) > 0}
        self.times = sorted(samples)
        self.values = [np.array(samples[t], dtype=np.float64) for t in self.times]

    def at(self, t, tolerance):
        index = bisect_right(self.times, t) - 1
        if index >= 0 and t - self.times[index] <= tolerance:
            return self.values[index]
        return None


def convert(session, target, episode, instruction, horizon_ns, tolerance, index):
    manifest = json.loads((session / "manifest.json").read_text())
    motion = read_csv(session / "motion.csv")
    joints = Signal(motion, "joints_ts_ns", [f"j{i}_mdeg" for i in range(1, 7)])
    gripper = Signal(motion, "gripper_ts_ns", ["grip_pos"])
    folder = Path("images") / str(episode)
    (target / folder).mkdir(parents=True)
    saved = 0
    skipped = 0
    first_frame = last_frame = None
    failures = Counter()
    for t, row, row_id, db in color_frames(session, manifest):
        if first_frame is None:
            first_frame = t
        last_frame = t
        start = joints.at(t, tolerance)
        end = joints.at(t + horizon_ns, tolerance)
        grip = gripper.at(t + horizon_ns, tolerance)
        outside_end = (bool(joints.times and gripper.times)
                       and t + horizon_ns > min(joints.times[-1], gripper.times[-1]))
        if start is None or end is None or grip is None or outside_end:
            failures["missing_joints_at_frame"] += int(start is None)
            failures["missing_joints_at_target"] += int(end is None)
            failures["missing_gripper_at_target"] += int(grip is None)
            failures["target_after_telemetry_end"] += int(outside_end)
            skipped += 1
            continue
        action = np.r_[np.deg2rad((end - start) / 1000), grip].tolist()
        blob, = db.execute("SELECT data FROM messages WHERE id=?", (row_id,)).fetchone()
        bgr = decode_yuyv(blob, int(row["width"]), int(row["height"]))
        path = folder / (row["frame_number"] + ".jpg")
        if not cv2.imwrite(str(target / path), bgr):
            raise OSError(f"Could not write {path}")
        index.write(json.dumps(dict(image=path.as_posix(), session=session.name, t_ns=t,
                                    instruction=instruction, action=action)) + "\n")
        saved += 1
    print(f"{session.name}: {saved} samples, {skipped} outside telemetry coverage")
    if saved == 0:
        (target / folder).rmdir()
        diagnostic = dict(session=session.name, matched_frames=skipped,
                          camera_range_ns=[first_frame, last_frame] if first_frame is not None else None,
                          joints_range_ns=[joints.times[0], joints.times[-1]] if joints.times else None,
                          gripper_range_ns=[gripper.times[0], gripper.times[-1]] if gripper.times else None,
                          failed_checks=dict(failures))
        print("Skipping empty episode:", json.dumps(diagnostic), flush=True)
        return diagnostic


def main():
    parser = argparse.ArgumentParser(description="Prepare synchronized D405 OpenVLA demonstrations")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--instruction", help="Single task shared by every session")
    group.add_argument("--instructions", type=Path, help="JSON object mapping session folder names to tasks")
    parser.add_argument("--horizon-ms", type=int, default=100)
    parser.add_argument("--max-age-ms", type=int, default=20)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"--out already exists: {args.out}. Use the prepared dataset or select a new path.")
    if not 0 <= args.val_fraction < 1:
        parser.error("--val-fraction must be in [0, 1)")
    if not 0 < args.max_age_ms < args.horizon_ms:
        parser.error("--max-age-ms must be positive and less than --horizon-ms")
    sessions = sorted(p.parent for p in args.data_root.rglob("manifest.json") if (p.parent / "motion.csv").is_file())
    if not sessions or len({s.name for s in sessions}) != len(sessions):
        parser.error("Expected session folders with unique names, manifest.json and motion.csv")
    tasks = json.loads(args.instructions.read_text(encoding="utf-8")) if args.instructions else {
        session.name: args.instruction for session in sessions}
    for session in sessions:
        if not isinstance(tasks.get(session.name), str) or not tasks[session.name].strip():
            parser.error(f"Missing task for {session.name}")
    random.Random(args.seed).shuffle(sessions)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        target = Path(tmp) / "prepared"
        target.mkdir()
        usable = []
        skipped = []
        for i, session in enumerate(sessions):
            print(f"[{i+1}/{len(sessions)}] Reading {session}", flush=True)
            part = Path(tmp) / f"{i}.jsonl"
            with part.open("w", encoding="utf-8") as index:
                diagnostic = convert(session, target, i, tasks[session.name].strip(),
                                     args.horizon_ms * 10**6, args.max_age_ms * 10**6, index)
            if diagnostic is None:
                usable.append(part)
            else:
                skipped.append(diagnostic)
        if not usable:
            parser.error("No session has synchronized samples; see per-session diagnostics above")
        n_val = min(len(usable)-1, max(1, round(args.val_fraction*len(usable)))) if args.val_fraction else 0
        print("Writing train and validation indexes", flush=True)
        for split, parts in [("train", usable[n_val:]), ("val", usable[:n_val])]:
            with (target / f"{split}.jsonl").open("wb") as index:
                for part in parts:
                    with part.open("rb") as source:
                        shutil.copyfileobj(source, index)
        print("Computing training action statistics", flush=True)
        with (target / "train.jsonl").open(encoding="utf-8") as index:
            low, high = np.quantile([json.loads(line)["action"] for line in index], [0.01, 0.99], axis=0)
        (target / "skipped_sessions.json").write_text(json.dumps(skipped, indent=2), encoding="utf-8")
        stats = {"real_arm": {"action": {"q01": low.tolist(), "q99": high.tolist()}}}
        (target / "dataset_statistics.json").write_text(json.dumps(stats))
        layout = dict(camera="d405", horizon_ms=args.horizon_ms, max_age_ms=args.max_age_ms,
                      action=["delta_j%d_rad" % i for i in range(1, 7)] + ["future_grip_pos_raw"])
        (target / "schema.json").write_text(json.dumps(layout, indent=2))
        target.rename(args.out)
    print(f"Prepared {len(usable)-n_val} train and {n_val} validation sessions in {args.out}; skipped {len(skipped)}")


if __name__ == "__main__":
    main()
