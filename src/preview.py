"""Print OpenVLA predictions for a D405 RGB stream or saved image."""
import argparse
import io
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from evaluate import load_predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--device", help="Linux V4L2 path for the D405 color stream")
    source.add_argument("--image", type=Path, help="Single color image from the robot camera")
    source.add_argument("--stdin-jpeg", action="store_true", help="One live JPEG over an SSH pipe")
    parser.add_argument("--task", default="pick up the toy and place it in a different location")
    args = parser.parse_args()
    predict = load_predictor(args.run, args.run / "adapter")

    def show(image):
        start = perf_counter()
        action = np.asarray(predict(image, args.task))
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError(f"Invalid action: {action}")
        print(json.dumps(dict(delta_j_rad=action[:6].tolist(), future_grip_pos_raw=float(action[6]),
                              inference_ms=round(1000 * (perf_counter() - start)))), flush=True)

    if args.stdin_jpeg:
        print("READY_FOR_JPEG", flush=True)
        data = sys.stdin.buffer.read(4_000_001)
        if len(data) > 4_000_000:
            parser.error("JPEG exceeds 4 MB")
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "JPEG" or image.size != (1280, 720):
                parser.error("Expected a 1280x720 D405 JPEG")
            show(image.convert("RGB"))
        return

    if args.image:
        with Image.open(args.image) as image:
            show(image.convert("RGB"))
        return

    camera = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    try:
        if not camera.isOpened():
            parser.error(f"Cannot open D405 color device {args.device}")
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        while True:
            ok, frame = camera.read()
            if not ok or frame.shape != (720, 1280, 3):
                raise RuntimeError("Expected a 1280x720 color frame from the D405")
            show(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()


if __name__ == "__main__":
    main()
