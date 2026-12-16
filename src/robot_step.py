"""On the robot PC: one D405 frame -> OpenVLA on nabo -> one supervised PiPER step."""
import argparse
import json
import math
import shlex
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import cv2


def wait_marker(process, marker):
    for line in process.stdout:
        if line.strip() == marker:
            return
        print(line.decode(errors="replace").rstrip(), file=sys.stderr)
    raise RuntimeError(f"Expected {marker.decode()}; process exited with {process.wait()}")


def close_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def capture(device):
    # Open after the controller has sampled the pose, so no old queued frames are used.
    camera = cv2.VideoCapture(str(device), cv2.CAP_V4L2)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Cannot open color camera {device}")
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        for _ in range(3):
            ok, frame = camera.read()
            if not ok or frame.shape != (720, 1280, 3):
                raise RuntimeError("Expected a 1280x720 D405 color image")
        ok, jpeg = cv2.imencode(".jpg", frame)
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        return jpeg.tobytes()
    finally:
        camera.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=Path, required=True, help="D405 color V4L2 device")
    parser.add_argument("--can", default="can0")
    parser.add_argument("--ssh", default="a-shangin@nabo")
    parser.add_argument("--project", default="/home/a-shangin/vla/OpenVla")
    parser.add_argument("--run", default="runs/arm-openvla-1epoch")
    parser.add_argument("--bridge", type=Path, default=Path("build/piper-step/piper_step"))
    parser.add_argument("--move", action="store_true", help="Offer exactly one confirmed MoveJ")
    args = parser.parse_args()
    if args.move and not sys.stdin.isatty():
        parser.error("--move requires a local operator terminal")
    if not args.bridge.is_file() or not args.device.exists():
        parser.error("Check --bridge executable and --device camera path")
    root = shlex.quote(args.project)
    command = (f"cd {root} && exec .venv/bin/python -u src/preview.py "
               f"--stdin-jpeg --run {shlex.quote(args.run)}")
    with ExitStack() as stack:
        print("Loading the adapter on nabo...", flush=True)
        worker = subprocess.Popen(["ssh", "-T", "-o", "ConnectTimeout=10", "--", args.ssh, command],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        stack.callback(close_process, worker)
        wait_marker(worker, b"READY_FOR_JPEG")
        bridge = subprocess.Popen([str(args.bridge.resolve()), args.can, "move" if args.move else "preview"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        stack.callback(close_process, bridge)
        wait_marker(bridge, b"CAPTURE_FRAME")
        start = monotonic()
        worker.stdin.write(capture(args.device))
        worker.stdin.close()
        # Consume the prediction immediately, before the CUDA process tears down.
        response = worker.stdout.readline()
        if not response:
            raise RuntimeError(f"Remote inference failed ({worker.wait()})")
        result = json.loads(response)
        delta = result["delta_j_rad"]
        if len(delta) != 6 or not all(math.isfinite(x) for x in delta):
            raise ValueError("Invalid remote joint prediction")
        print(f"Frame to response: {monotonic()-start:.3f} s. Prediction: {result}", flush=True)
        bridge.communicate((" ".join(map(str, delta)) + "\n").encode())
        if bridge.returncode:
            raise SystemExit(bridge.returncode)


if __name__ == "__main__":
    main()
