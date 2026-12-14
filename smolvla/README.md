# SmolVLA part of the project

Fine-tuning SmolVLA (lerobot/smolvla_base, LoRA r16) on our two-camera pick-and-place dataset and the offline evaluation used in the presentation.

- `scripts/` — data extraction and LeRobot conversion (`extract_v2.py`, `build_v2.py`), training (`train_smolvla.sh`, `train_cached.py`), evaluation (`eval_core.py`: place error, command test, input ablations), statistics (`camera_effect.py`, `pooled_groups.py`, `layout_leak.py`, `word_offset_cv.py`), figures and videos (`figs_deck.py`, `scene_video.py`), the edited-image experiment (`synth_build.py`, `synth_eval.py`, `synth_v2.sh`).
- `deck/gen_v3.py` — generates the slides of the presentation.
- `PLAN.md` — working log: decisions, all numbers and corrections.

The scripts ran inside a Docker container on the lab GPU server, with the dataset under `/storage/fish_vla` (not included here).
