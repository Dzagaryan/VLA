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
from result_paths import results_for


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def cdr_payload(blob):
    if blob.startswith(bytes.fromhex("28 b5 2f fd")):
        try:
            from compression import zstd  # Python 3.14+
        except ImportError:
            import zstandard as zstd  # server environment (Python 3.10)
        return zstd.decompress(blob)
    return blob


def decode_yuyv(blob, width, height):
    """Read little-endian ROS 2 sensor_msgs/Image with CDR alignment."""
    blob = cdr_payload(blob)
    if blob[:2] != b"\x00\x01":
        raise ValueError("Expected little-endian CDR image in camera bag")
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


def color_frames(session, manifest, camera="d405"):
    rows = read_csv(session / f"{camera}_color.csv")
    if not rows:
        print(f"{session.name}: empty {camera} frame CSV", flush=True)
        return
    csv_counts = Counter(int(row["frame_number"]) for row in rows)
    by_number = {int(row["frame_number"]): row for row in rows}

    bag = session / manifest[f"camera.{camera}.bag"]
    print(f"{session.name}: reading {camera} metadata from {bag}", flush=True)
    with closing(sqlite3.connect(bag.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        def topic(suffix):
            (topic_id,), = db.execute("SELECT id FROM topics WHERE name LIKE ?",
                                      ("%/Color_0/image/" + suffix,)).fetchall()
            return topic_id

        metadata = {}
        for ts, blob in db.execute("SELECT timestamp, data FROM messages WHERE topic_id=?", (topic("metadata"),)):
            blob = cdr_payload(blob)
            length, = struct.unpack_from("<I", blob, 4)
            fields = dict(s.split("=", 1) for s in blob[8:8+length].rstrip(b"\0").decode().split(";") if "=" in s)
            # Multiple metadata messages at the same timestamp are ambiguous.
            number = fields.get("Frame number")
            metadata[ts] = int(number) if number is not None and ts not in metadata else None
        previous = 0
        # Sort only row IDs/timestamps, never the multi-megabyte payloads.
        ids = db.execute("SELECT id, timestamp FROM messages WHERE topic_id=? ORDER BY timestamp",
                         (topic("data"),)).fetchall()
        print(f"{session.name}: processing {len(ids)} {camera} images", flush=True)
        image_counts = Counter(metadata.get(ts) for _, ts in ids)
        skipped = Counter()
        matched = 0
        next_update = monotonic() + 15
        for i, (row_id, ts) in enumerate(ids):
            if monotonic() >= next_update:
                print(f"{session.name}: processed {i}/{len(ids)} {camera} images", flush=True)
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
        print(f"{session.name}: {camera} matched {matched}/{len(ids)} images; "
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


def observations(session, manifest, camera, second, max_lag_ns, failures):
    primary = color_frames(session, manifest, camera)
    if not second:
        for frame in primary:
            yield frame, None
        return
    # Keep only references to validated secondary frames; read pixels for accepted pairs.
    secondary = [(t, row, row_id) for t, row, row_id, _ in color_frames(session, manifest, second)]
    times = [s[0] for s in secondary]
    uri = (session / manifest[f"camera.{second}.bag"]).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for frame in primary:
            t = frame[0]
            i = bisect_right(times, t) - 1
            if i < 0 or t - times[i] > max_lag_ns:
                failures["missing_recent_secondary"] += 1
                continue
            yield frame, (*secondary[i], db)


def save_frame(frame, path):
    _, row, row_id, db = frame
    blob, = db.execute("SELECT data FROM messages WHERE id=?", (row_id,)).fetchone()
    bgr = decode_yuyv(blob, int(row["width"]), int(row["height"]))
    if not cv2.imwrite(str(path), bgr):
        raise OSError(f"Could not write {path}")


def convert(session, target, episode, instruction, horizon_ns, tolerance, index, camera="d405", session_id=None,
            second=None, max_lag_ns=40_000_000):
    manifest = json.loads((session / "manifest.json").read_text())
    motion = read_csv(session / "motion.csv")
    session_id = session_id or session.name
    if not motion:
        print(f"Skipping {session_id}: motion.csv contains no telemetry", flush=True)
        return dict(session=session_id, reason="empty motion.csv")
    for view in (camera, second) if second else (camera,):
        bag_name = manifest.get(f"camera.{view}.bag")
        if not bag_name or not (session / bag_name).is_file() or not (session / f"{view}_color.csv").is_file():
            print(f"Skipping {session_id}: missing {view} bag or color CSV", flush=True)
            return dict(session=session_id, reason=f"missing {view} bag or color CSV")
    joints = Signal(motion, "joints_ts_ns", [f"j{i}_mdeg" for i in range(1, 7)])
    gripper = Signal(motion, "gripper_ts_ns", ["grip_pos"])
    folder = Path("images") / str(episode)
    (target / folder).mkdir(parents=True)
    saved = 0
    skipped = 0
    first_frame = last_frame = None
    failures = Counter()
    for frame, auxiliary in observations(session, manifest, camera, second, max_lag_ns, failures):
        t, row, _, _ = frame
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
        path = folder / (row["frame_number"] + ".jpg")
        save_frame(frame, target / path)
        views = {}
        if auxiliary is not None:
            aux_path = folder / (second + "-" + auxiliary[1]["frame_number"] + ".jpg")
            if not (target / aux_path).exists():
                save_frame(auxiliary, target / aux_path)
            views = dict(image_secondary=aux_path.as_posix(), secondary_t_ns=auxiliary[0])
        index.write(json.dumps(dict(image=path.as_posix(), session=session_id, t_ns=t,
                                    instruction=instruction, action=action, **views)) + "\n")
        saved += 1
    print(f"{session.name}: {saved} samples, {skipped} outside telemetry coverage")
    if second:
        print(f"{session.name}: skipped {failures['missing_recent_secondary']} unpaired {camera} frames")
    if saved == 0:
        (target / folder).rmdir()
        diagnostic = dict(session=session_id, matched_frames=skipped,
                          camera_range_ns=[first_frame, last_frame] if first_frame is not None else None,
                          joints_range_ns=[joints.times[0], joints.times[-1]] if joints.times else None,
                          gripper_range_ns=[gripper.times[0], gripper.times[-1]] if gripper.times else None,
                          failed_checks=dict(failures))
        print("Skipping empty episode:", json.dumps(diagnostic), flush=True)
        return diagnostic


def split_sessions(usable, val_fraction, test_fraction):
    n = len(usable)
    if test_fraction and n < 2 + bool(val_fraction):
        raise ValueError("Too few usable sessions for separate train, validation and test splits")
    n_test = min(max(1, round(n * test_fraction)), n - 1 - bool(val_fraction)) if test_fraction else 0
    n_val = min(max(1, round(n * val_fraction)), n - 1 - n_test) if val_fraction else 0
    return {"train": usable[n_test+n_val:], "val": usable[n_test:n_test+n_val], "test": usable[:n_test]}


def main():
    parser = argparse.ArgumentParser(description="Prepare synchronized RealSense OpenVLA demonstrations")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--inspect", action="store_true", help="Check CSV row counts and bag paths without decoding images")
    parser.add_argument("--camera", choices=["d405", "d435"], default="d405")
    parser.add_argument("--second-camera", choices=["d405", "d435"])
    parser.add_argument("--max-view-lag-ms", type=int, default=40)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--instruction", help="Single task shared by every session")
    group.add_argument("--instructions", type=Path, help="JSON object mapping session folder names to tasks")
    parser.add_argument("--horizon-ms", type=int, default=100)
    parser.add_argument("--max-age-ms", type=int, default=20)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.0, help="Fraction of usable sessions for final testing")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.camera == args.second_camera or args.max_view_lag_ms < 0:
        parser.error("Use two distinct cameras and a nonnegative inter-camera lag")
    if not args.inspect and (args.out is None or not (args.instruction or args.instructions)):
        parser.error("Preparation requires --out and either --instruction or --instructions")
    if not args.inspect and args.out.exists():
        parser.error(f"--out already exists: {args.out}. Use the prepared dataset or select a new path.")
    if not args.inspect:
        metadata = results_for(args.out)
        if metadata.exists() or metadata == args.out.resolve():
            parser.error(f"Preparation needs a new, separate metadata directory: {metadata}")
    if not 0 <= args.val_fraction < 1:
        parser.error("--val-fraction must be in [0, 1)")
    if not 0 <= args.test_fraction < 1 - args.val_fraction:
        parser.error("Require test-fraction >= 0 and val-fraction + test-fraction < 1")
    if not 0 < args.max_age_ms < args.horizon_ms:
        parser.error("--max-age-ms must be positive and less than --horizon-ms")
    sessions = sorted(p.parent for p in args.data_root.rglob("manifest.json") if (p.parent / "motion.csv").is_file())
    if not sessions:
        parser.error(f"No sessions with manifest.json and motion.csv under {args.data_root}")
    names = Counter(s.name for s in sessions)
    ids = {s: s.name if names[s.name] == 1 else s.relative_to(args.data_root).as_posix() for s in sessions}
    if args.inspect:
        candidates = 0
        for s in sessions:
            manifest = json.loads((s / "manifest.json").read_text())
            csv_path = s / f"{args.camera}_color.csv"
            bag_name = manifest.get(f"camera.{args.camera}.bag")
            has_bag = bool(bag_name and (s / bag_name).is_file())
            color_count = len(read_csv(csv_path)) if csv_path.is_file() else 0
            motion_count = len(read_csv(s / "motion.csv"))
            usable = bool(has_bag and color_count and motion_count)
            if args.second_camera:
                extra = args.second_camera
                aux_csv = s / f"{extra}_color.csv"
                aux_bag = manifest.get(f"camera.{extra}.bag")
                aux_count = len(read_csv(aux_csv)) if aux_csv.is_file() else 0
                usable = usable and bool(aux_bag and (s / aux_bag).is_file() and aux_count)
                print(f"{ids[s]}: {extra} frames={aux_count}")
            candidates += int(usable)
            print(f"{ids[s]}: {args.camera} frames={color_count}, motion rows={motion_count}, bag={has_bag}")
        print(f"{candidates}/{len(sessions)} candidates before timestamp matching")
        minimum = (2 + bool(args.val_fraction)) if args.test_fraction else 1
        if candidates < minimum:
            parser.error("Insufficient candidate sessions for requested splits")
        return
    tasks = json.loads(args.instructions.read_text(encoding="utf-8")) if args.instructions else {
        ids[session]: args.instruction for session in sessions}
    for session in sessions:
        if not isinstance(tasks.get(ids[session]), str) or not tasks[ids[session]].strip():
            parser.error(f"Missing task for {ids[session]}")
    random.Random(args.seed).shuffle(sessions)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    metadata.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp, TemporaryDirectory(dir=metadata.parent) as meta_tmp:
        frames = Path(tmp) / "frames"
        frames.mkdir()
        target = Path(meta_tmp) / "prepared"
        target.mkdir()
        usable = []
        skipped = []
        for i, session in enumerate(sessions):
            print(f"[{i+1}/{len(sessions)}] Reading {session}", flush=True)
            part = Path(tmp) / f"{i}.jsonl"
            with part.open("w", encoding="utf-8") as index:
                diagnostic = convert(session, frames, i, tasks[ids[session]].strip(),
                                     args.horizon_ms * 10**6, args.max_age_ms * 10**6, index, args.camera, ids[session],
                                     args.second_camera, args.max_view_lag_ms * 10**6)
            if diagnostic is None:
                usable.append((ids[session], part))
            else:
                skipped.append(diagnostic)
        if not usable:
            parser.error("No session has synchronized samples; see per-session diagnostics above")
        try:
            splits = split_sessions(usable, args.val_fraction, args.test_fraction)
        except ValueError as exc:
            parser.error(str(exc))
        print("Writing split indexes", flush=True)
        for split, parts in splits.items():
            with (target / f"{split}.jsonl").open("wb") as index:
                for _, part in parts:
                    with part.open("rb") as source:
                        shutil.copyfileobj(source, index)
        print("Computing training action statistics", flush=True)
        with (target / "train.jsonl").open(encoding="utf-8") as index:
            low, high = np.quantile([json.loads(line)["action"] for line in index], [0.01, 0.99], axis=0)
        (target / "skipped_sessions.json").write_text(json.dumps(skipped, indent=2), encoding="utf-8")
        stats = {"real_arm": {"action": {"q01": low.tolist(), "q99": high.tolist()}}}
        (target / "dataset_statistics.json").write_text(json.dumps(stats))
        split_info = {split: [name for name, _ in parts] for split, parts in splits.items()}
        (target / "sessions_by_split.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")
        layout = dict(source_root=str(args.data_root.resolve()), camera=args.camera,
                      horizon_ms=args.horizon_ms, max_age_ms=args.max_age_ms,
                      action=["delta_j%d_rad" % i for i in range(1, 7)] + ["future_grip_pos_raw"])
        if args.second_camera:
            layout.update(second_camera=args.second_camera, max_view_lag_ms=args.max_view_lag_ms)
        (target / "schema.json").write_text(json.dumps(layout, indent=2))
        frames.rename(args.out)
        try:
            target.rename(metadata)
        except OSError:
            args.out.rename(frames)
            raise
    counts = ", ".join(f"{len(parts)} {split}" for split, parts in splits.items())
    print(f"Prepared {counts} sessions; images in {args.out}, indexes in {metadata}; skipped {len(skipped)}")


if __name__ == "__main__":
    main()
