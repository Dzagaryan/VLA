"""lerobot-train with the decoded-frame cache and a small CPU thread budget.
Same arguments as lerobot-train. Run it under `taskset -c 240-255` (see train_smolvla.sh)."""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
import frame_cache

frame_cache.patch()

# Optional regularisation: Gaussian noise on the robot state input during training only.
# STATE_NOISE = "deg_for_joints,mm_for_gripper", e.g. "0.5,1.0". Applied in raw units, before normalisation.
_noise = os.environ.get("STATE_NOISE")
if _noise:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    j_sd, g_sd = (float(x) for x in _noise.split(","))
    _sd = torch.tensor([j_sd] * 6 + [g_sd])
    _orig_getitem = LeRobotDataset.__getitem__

    def _noisy_getitem(self, idx):
        item = _orig_getitem(self, idx)
        st = item["observation.state"]
        item["observation.state"] = st + torch.randn_like(st) * _sd[: st.shape[-1]]
        return item

    LeRobotDataset.__getitem__ = _noisy_getitem
    print(f"state noise on: joints {j_sd} deg, gripper {g_sd} mm", flush=True)
# Optional: relative actions. REL_ACTIONS=1 -> the policy learns action_chunk - current_state (all chunk steps
# relative to the state at the start of the chunk). Normalisation stats of "action" are replaced by the stats of
# these relative actions over the train episodes. Inference adds the state back (policy_io.load_policy).
if os.environ.get("REL_ACTIONS") == "1":
    import glob as _glob, json as _json
    import numpy as _np
    import pyarrow.parquet as _pq
    from lerobot.datasets.lerobot_dataset import LeRobotDataset as _LD
    _root = os.environ.get("DATASET_ROOT", "/storage/fish_vla/lerobot/fish_wrist_v1")
    _train = set(_json.load(open(f"{_root}/splits.json"))["train"])
    _t = _pq.read_table(sorted(_glob.glob(f"{_root}/data/*/*.parquet"))).to_pandas()
    _rel = []
    for _ep, _g in _t.groupby("episode_index"):
        if int(_ep) not in _train:
            continue
        _g = _g.sort_values("frame_index"); _s = _np.stack(_g["observation.state"].values); _a = _np.stack(_g["action"].values)
        _T = len(_s)
        for _k in range(50):
            _rel.append(_a[_np.minimum(_np.arange(_T) + _k, _T - 1)] - _s)
    _rel = _np.concatenate(_rel)
    _REL_STATS = {"mean": _rel.mean(0), "std": _rel.std(0), "min": _rel.min(0), "max": _rel.max(0)}
    print("relative actions on; std per dim:", _np.round(_REL_STATS["std"], 2), flush=True)
    _orig_init = _LD.__init__

    def _init(self, *a, **k):
        _orig_init(self, *a, **k)
        for _key, _v in _REL_STATS.items():
            if _key in self.meta.stats["action"]:
                self.meta.stats["action"][_key] = _v.astype(_np.float32)

    _LD.__init__ = _init
    _prev_getitem = _LD.__getitem__

    def _rel_getitem(self, idx):
        item = _prev_getitem(self, idx)
        st = item["observation.state"]
        st = st[-1] if st.dim() == 2 else st  # in training the state comes with a time axis: (1, 7)
        item["action"] = item["action"] - st.unsqueeze(0)
        return item

    _LD.__getitem__ = _rel_getitem
# Optional: continue training from a LoRA checkpoint (PEFT_TRAINABLE=1 with --policy.path=<adapter dir>, no --peft):
# LeRobot loads the adapter with PeftModel.from_pretrained, which freezes it by default; this keeps it trainable.
if os.environ.get("PEFT_TRAINABLE") == "1":
    import peft as _peft
    _pf_orig = _peft.PeftModel.from_pretrained.__func__

    def _pf(cls, model, model_id, *a, **k):
        k["is_trainable"] = True
        return _pf_orig(cls, model, model_id, *a, **k)

    _peft.PeftModel.from_pretrained = classmethod(_pf)
    print("PEFT adapter loaded as trainable", flush=True)
# Optional light image augmentation (AUG=light): per sample and per camera, brightness and contrast x U(0.8, 1.2)
# and a shift of up to +-4 px (edge pixels replicated). No hue change (object colour carries the object identity),
# no rotation, no camera dropout.
if os.environ.get("AUG") == "light":
    import torch.nn.functional as _F
    from lerobot.datasets.lerobot_dataset import LeRobotDataset as _LDa
    _aug_prev = _LDa.__getitem__

    def _aug_one(x):
        shp = x.shape; x = x.reshape(-1, *shp[-3:])
        b = torch.empty(1).uniform_(0.8, 1.2); c = torch.empty(1).uniform_(0.8, 1.2)
        m = x.mean(dim=(-3, -2, -1), keepdim=True)
        x = ((x - m) * c + m) * b
        dx, dy = (int(v) for v in torch.randint(-4, 5, (2,)))
        x = _F.pad(x, (4, 4, 4, 4), mode="replicate")[..., 4 + dy:4 + dy + shp[-2], 4 + dx:4 + dx + shp[-1]]
        return x.clamp_(0, 1).reshape(shp)

    def _aug_getitem(self, idx):
        item = _aug_prev(self, idx)
        for k in list(item):
            v = item[k]
            if k.startswith("observation.images.") and torch.is_tensor(v) and v.is_floating_point() and v.dim() >= 3:
                item[k] = _aug_one(item[k])
        return item

    _LDa.__getitem__ = _aug_getitem
    print("light image augmentation on", flush=True)
# Optional reweighted sampling for things_v2 (BALANCE=1): the dataset index is replaced by a weighted draw.
#   more_* frames up to 0.5 s after the grasp (where the command decides the target) x PREGRASP_W (3), the rest x1;
#   the three objects of more_* get equal total weight; fish2cam frames x FISH2CAM_W (default 0.5).
#   LAYOUT_W=1: the pre-grasp weight is 1 + 6 * (1 - p_layout) instead (scenes where the layout does not name the target).
#   The task text is redrawn per item from the 3 training wordings of the episode's object.
if os.environ.get("BALANCE") == "1":
    import json as _jb
    import numpy as _npb
    from lerobot.datasets.lerobot_dataset import LeRobotDataset as _LDb
    _broot = os.environ["DATASET_ROOT"]
    _brep = {r["episode"]: r for r in _jb.load(open(f"{_broot}/build_report.json"))}
    _btmpl = _jb.load(open(f"{_broot}/splits.json"))["templates"][:3]
    _bf2c = float(os.environ.get("FISH2CAM_W", "0.5"))
    _bprev = _LDb.__getitem__

    def _btable(self):
        ep = _npb.asarray(self.hf_dataset["episode_index"]).astype(int).ravel()
        fi = _npb.asarray(self.hf_dataset["frame_index"]).astype(int).ravel()
        w = _npb.ones(len(ep))
        grp = _npb.array([_brep[e]["group"] for e in ep]); obj = _npb.array([_brep[e]["object"] for e in ep])
        gt = _npb.array([_brep[e]["grasp_tick"] if _brep[e]["grasp_tick"] is not None else 10 ** 6 for e in ep])
        more = grp != "fish2cam"
        pre_ = more & (fi <= gt + 15)
        if os.environ.get("LAYOUT_W") == "1":
            # weight by layout ambiguity: 1 + 6 * (1 - p), p = leave-one-out kNN-5 probability that the layout alone
            # names the target (viz/layout_leak.json); scenes where only the text decides get up to x7
            _pt = _jb.load(open("/storage/fish_vla/viz/layout_leak.json"))["p_true_knn5_by_episode"]
            amb = _npb.array([1 + 6 * (1 - _pt[str(e)]) if str(e) in _pt else 3.0 for e in ep])
            w[pre_] = amb[pre_]
        else:
            w[pre_] = float(os.environ.get("PREGRASP_W", "3"))
        tot = {o: w[more & (obj == o)].sum() for o in ("fish", "pig", "corn")}
        mean_tot = _npb.mean([v for v in tot.values() if v > 0])
        for o, v in tot.items():
            if v > 0:
                w[more & (obj == o)] *= mean_tot / v
        w[~more] *= _bf2c
        self._bal = (_npb.cumsum(w) / w.sum(), ep, obj)
        print("balanced sampling: weight share fish2cam %.2f, more_* pre-grasp %.2f" % (
            w[~more].sum() / w.sum(), w[more & (fi <= gt + 15)].sum() / w.sum()), flush=True)

    def _bgetitem(self, idx):
        if not hasattr(self, "_bal"):
            _btable(self)
        cdf, ep, obj = self._bal
        j = int(min(_npb.searchsorted(cdf, float(torch.rand(1))), len(cdf) - 1))
        item = _bprev(self, j)
        item["task"] = _btmpl[int(torch.randint(3, (1,)))].format(obj[j])
        return item

    _LDb.__getitem__ = _bgetitem
    print("reweighted sampling on", flush=True)
# Optional synthetic re-layout (SYNTH=/storage/fish_vla/synth/relayout_ext): for a frame that has re-layout images
# (scripts/synth_build.py), with probability SYNTH_P (0.6) the external image is replaced by one of them and the task
# names that image's target (a training wording drawn at random). Applied after the sampler above.
if os.environ.get("SYNTH"):
    import json as _js
    import numpy as _nps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset as _LDs
    _sp = os.environ["SYNTH"]; _sm = _js.load(open(_sp + ".json"))
    _sarr = _nps.memmap(_sp + ".u8", _nps.uint8, "r", shape=tuple(_sm["shape"]))
    _skey = {}
    for _i, _r in enumerate(_sm["rows"]):
        if _r["split"] == "train":
            _skey.setdefault((_r["ep"], _r["frame"]), []).append(_i)
    _sP = float(os.environ.get("SYNTH_P", "0.6"))
    _stmpl = _js.load(open(f"{os.environ['DATASET_ROOT']}/splits.json"))["templates"][:3]
    _sprev = _LDs.__getitem__

    _sQ = float(os.environ.get("SYNTH_Q", "0.25"))
    _srows = [i for i, _r in enumerate(_sm["rows"]) if _r["split"] == "train"]

    def _sgetitem(self, idx):
        # with probability SYNTH_Q the item is a re-layout frame drawn directly (index of its base frame in this
        # dataset); otherwise the normal sampler's item, whose external image is still replaced with p = SYNTH_P
        # when that frame has re-layout images
        if _sQ > 0 and float(torch.rand(1)) < _sQ:
            if not hasattr(self, "_spos"):
                _ep = _nps.asarray(self.hf_dataset["episode_index"]).astype(int).ravel()
                _fi = _nps.asarray(self.hf_dataset["frame_index"]).astype(int).ravel()
                self._spos = {(int(a_), int(b_)): i_ for i_, (a_, b_) in enumerate(zip(_ep, _fi))}
            r = _srows[int(torch.randint(len(_srows), (1,)))]
            base = _bprev if os.environ.get("BALANCE") == "1" else _sprev
            item = base(self, self._spos[(_sm["rows"][r]["ep"], _sm["rows"][r]["frame"])])
            force = True
        else:
            item = _sprev(self, idx); force = False; r = None
        rows = _skey.get((int(item["episode_index"]), int(item["frame_index"])))
        if os.environ.get("SYNTH_REAL") == "1":
            # control: the same frames drawn as often, but the real image and the real target's wording
            if force:
                item["task"] = _stmpl[int(torch.randint(3, (1,)))].format(_sm["rows"][r]["orig_target"])
            return item
        if force or (rows and float(torch.rand(1)) < _sP):
            if r is None:
                r = rows[int(torch.randint(len(rows), (1,)))]
            x = torch.from_numpy(_nps.ascontiguousarray(_sarr[r])).permute(2, 0, 1).float().div_(255)
            if os.environ.get("AUG") == "light":
                x = _aug_one(x)
            item["observation.images.ext"] = x.reshape(item["observation.images.ext"].shape)
            item["task"] = _stmpl[int(torch.randint(3, (1,)))].format(_sm["rows"][r]["target"])
        return item

    _LDs.__getitem__ = _sgetitem
    print("synthetic re-layout on:", sum(len(v) for v in _skey.values()), "images for", len(_skey), "train frames, p =", _sP, "q =", _sQ, flush=True)
# Optional wrist gate (WRIST_GATE=1): the wrist image is black before the grasp (frame < grasp_tick), so the target
# choice cannot come from the wrist view; after the grasp the wrist camera works as usual. eval_core.py --wrist_gate.
if os.environ.get("WRIST_GATE") == "1":
    import json as _jw
    from lerobot.datasets.lerobot_dataset import LeRobotDataset as _LDw
    _wrep = {r["episode"]: r for r in _jw.load(open(f"{os.environ['DATASET_ROOT']}/build_report.json"))}
    _wprev = _LDw.__getitem__

    def _wgetitem(self, idx):
        item = _wprev(self, idx)
        g = _wrep[int(item["episode_index"])]["grasp_tick"]
        if g is None or int(item["frame_index"]) < g:
            item["observation.images.wrist"] = torch.zeros_like(item["observation.images.wrist"])
        return item

    _LDw.__getitem__ = _wgetitem
    print("wrist gate on: wrist image black before the grasp", flush=True)
from lerobot.scripts.lerobot_train import main

if __name__ == "__main__":
    main()
