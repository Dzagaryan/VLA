"""Check SAM 2 masks of the three objects on external frames, prompted by the colour-blob pixel of each object."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(2)
import frame_cache
frame_cache.patch()
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from transformers import Sam2Model, Sam2Processor
from PIL import Image
ROOT = "/storage/fish_vla/lerobot/things_v2"
rep = {r["episode"]: r for r in json.load(open(f"{ROOT}/build_report.json"))}
oxy = json.load(open("/storage/fish_vla/viz/object_xy.json"))["episodes"]
ds = LeRobotDataset("local/things_v2", root=ROOT, video_backend="pyav")
start = {e: int(ds.meta.episodes[e]["dataset_from_index"]) for e in rep}
dev = "cuda"
model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-small").to(dev).eval(); proc = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-small")
COL = {"fish": (32, 178, 160), "pig": (236, 72, 153), "corn": (250, 190, 30)}
outs = []
for e in [95, 131, 167, 120, 150]:
    r = rep[e]; o = oxy[r["name"]]
    it = ds[start[e] + 30]
    img = (it["observation.images.ext"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    objs = [k for k in ("fish", "pig", "corn") if o["px"].get(k)]
    pts = [[list(map(float, o["px"][k]))] for k in objs]
    inp = proc(images=Image.fromarray(img), input_points=[pts], input_labels=[[[1] for _ in objs]], return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**inp, multimask_output=False)
    masks = proc.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0][:, 0].numpy() > 0
    vis = img.copy().astype(float)
    for k, m in zip(objs, masks):
        vis[m] = vis[m] * 0.4 + np.array(COL[k]) * 0.6
        print(e, k, "mask px", int(m.sum()), "score", out.iou_scores[0, objs.index(k)].flatten().tolist())
    outs.append(np.concatenate([img, vis.astype(np.uint8)], 1))
Image.fromarray(np.concatenate(outs, 0)).save("/storage/fish_vla/viz/synth/sam_test.jpg", quality=85)
