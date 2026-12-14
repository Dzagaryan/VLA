"""Decoded-frame cache for LeRobot video datasets.

Video decoding was ~40% of every SmolVLA training step and the main CPU consumer. This module decodes each
dataset mp4 once into a raw uint8 file (frames x H x W x 3) next to the dataset and patches
LeRobotDataset._query_videos to read frames from it (np.memmap, shared through the page cache).

build:  python scripts/frame_cache.py /storage/fish_vla/lerobot/fish_wrist_v1
use:    import frame_cache; frame_cache.patch()   (before the dataset is created)
"""
import glob, json, os, sys

import numpy as np

CACHE_DIR = "frame_cache"


def _cache_paths(video_path):
    video_path = str(video_path)
    root, rel = video_path.split("/videos/", 1)
    base = os.path.join(root, CACHE_DIR, rel[:-4])
    return base + ".u8", base + ".json"


def build(root):
    import av
    for vp in sorted(glob.glob(os.path.join(root, "videos", "**", "*.mp4"), recursive=True)):
        raw, meta = _cache_paths(vp)
        if os.path.exists(meta):
            print("exists", meta); continue
        os.makedirs(os.path.dirname(raw), exist_ok=True)
        with av.open(vp) as c:
            s = c.streams.video[0]
            fps = float(s.average_rate)
            frames = [f.to_ndarray(format="rgb24") for f in c.decode(s)]
        arr = np.stack(frames)
        arr.tofile(raw)
        json.dump({"shape": list(arr.shape), "fps": fps}, open(meta, "w"))
        print(vp, arr.shape, fps, flush=True)


_MM = {}


def _get(video_path):
    if video_path not in _MM:
        raw, meta = _cache_paths(video_path)
        m = json.load(open(meta))
        _MM[video_path] = (np.memmap(raw, np.uint8, "r", shape=tuple(m["shape"])), m["fps"])
    return _MM[video_path]


def patch():
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    def _query_videos(self, query_timestamps, ep_idx):
        ep = self.meta.episodes[ep_idx]
        item = {}
        for vid_key, query_ts in query_timestamps.items():
            from_ts = ep[f"videos/{vid_key}/from_timestamp"]
            arr, fps = _get(str(self.root / self.meta.get_video_file_path(ep_idx, vid_key)))
            idx = [min(int(round((from_ts + t) * fps)), len(arr) - 1) for t in query_ts]
            x = torch.from_numpy(np.ascontiguousarray(arr[idx])).permute(0, 3, 1, 2).float().div_(255)
            item[vid_key] = x.squeeze(0)
        return item

    LeRobotDataset._query_videos = _query_videos


if __name__ == "__main__":
    build(sys.argv[1])
