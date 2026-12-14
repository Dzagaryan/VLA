"""Load a fine-tuned LeRobot policy checkpoint (plain or PEFT/LoRA adapter) with its pre/post processors."""
import os

import torch

RENAME = {"observation.images.wrist": "observation.images.camera1"}


def load_policy(ckpt, device="cuda"):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cls = get_policy_class(cfg.type)
    if getattr(cfg, "use_peft", False):
        from peft import PeftConfig, PeftModel
        pc = PeftConfig.from_pretrained(ckpt)
        cfg.pretrained_path = pc.base_model_name_or_path
        base = cls.from_pretrained(pc.base_model_name_or_path, config=cfg)
        policy = PeftModel.from_pretrained(base, ckpt, config=pc).merge_and_unload()
    else:
        policy = cls.from_pretrained(ckpt)
    policy = policy.to(device).eval()
    run_dir = os.path.normpath(os.path.join(os.path.dirname(ckpt.rstrip("/")), "..", ".."))
    # policies started from smolvla_base expect cameraN (renamed); policies built fresh keep the dataset key.
    # The run's rename map is in runs/<run>.RENAME (written by train_smolvla.sh); stage-0 runs have none.
    if os.path.exists(run_dir + ".RENAME"):
        import json
        rename = json.load(open(run_dir + ".RENAME"))
    else:
        rename = RENAME if "observation.images.camera1" in policy.config.input_features else {}
    pre, post = make_pre_post_processors(
        policy.config, pretrained_path=ckpt,
        preprocessor_overrides={"device_processor": {"device": device},
                                "rename_observations_processor": {"rename_map": rename}})
    # marker file next to the run directory: runs/<run>.REL_ACTIONS (LeRobot refuses a pre-existing run dir)
    rel = os.path.exists(run_dir + ".REL_ACTIONS")
    policy.rename_map = rename
    return policy, pre, Post(post, rel)


class Post:
    """Postprocessor wrapper: for relative-action runs adds the current state back. Call as post(pred, state)."""
    def __init__(self, post, rel):
        self.post, self.rel = post, rel

    def __call__(self, pred, state=None):
        out = self.post(pred)
        if self.rel:
            assert state is not None, "relative-action policy needs the state"
            out = out + state.to(out.device).unsqueeze(1).to(out.dtype)
        return out
