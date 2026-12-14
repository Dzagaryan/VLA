"""Quick check of a built LeRobot dataset: loads it, decodes a frame, prints state ranges."""
import sys, torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
root = sys.argv[1]
ds = LeRobotDataset("local/" + root.rstrip("/").split("/")[-1], root=root, video_backend="pyav")
print("frames", len(ds), "episodes", ds.num_episodes, "fps", ds.fps)
x = ds[min(100, len(ds) - 1)]
print({k: (tuple(v.shape), str(v.dtype)) if hasattr(v, "shape") else v for k, v in x.items()})
s = torch.stack([ds[i]["observation.state"] for i in range(0, len(ds), 5)])
print("state min", [round(v, 1) for v in s.min(0).values.tolist()])
print("state max", [round(v, 1) for v in s.max(0).values.tolist()])
