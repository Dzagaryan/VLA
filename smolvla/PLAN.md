# Final project: fine-tuning a VLA on wrist-camera fish demonstrations

> Stage 0 (fish_wrist_v1, wrist only). The final experiment uses things_v2 with two cameras: see "Stage 1" and "Night of 2026-12-12/13" below.

Setup: AgileX Piper-like arm, wrist D405 only (the D435 looks at the ceiling), 99 demos (~11 s), task text
"pick up the fish and put it on the plate". Dataset `/storage/fish_vla/lerobot/fish_wrist_v1` (container `amir_nas_gpu`),
split 79 / 10 / 10 (train / val / test) in `splits.json`. One GPU (physical GPU 1), CPU cores 240–255 only.

## Plan, by priority

- [x] 1. SmolVLA expert-only fine-tune, 5000 steps, validation every 500 steps (`runs/smolvla_v3`). Best: step 4000, val plan error 0.77 / 1.76 / 4.74 deg (mean over first 1 / 10 / 50 steps) vs hold-still 0.26 / 1.42 / 5.74.
- [~] 2. (superseded by the things_v2 figures) Visuals on the best SmolVLA checkpoint: "plan vs human" video (2 val episodes), error vs horizon, grasp/release timing.
- [x] 3. Input ablations (v3, step 4000; `runs/smolvla_v3/analysis_ablate.log`) (no retraining): black / foreign image, empty / wrong text, zero / noisy state, stale frame 0.1 / 0.3 / 0.5 s.
- [~] 4. (dropped) Offline replanning: execute n of 50 plan steps (n = 1, 5, 10, 25, 50), stitch, compare with the demo; temporal ensembling.
- [~] 5. (dropped: needs `hf auth login` by the user) π0.5 LoRA fine-tune (main model): smoke run for speed/memory, then full run with validation.
- [~] 6. (superseded by the core runs) SmolVLA training variants, queued (`scripts/run_queue.sh`): regularised (v4_reg: image aug + state noise + wd 0.01), full, no robot pretraining, LoRA on VLM + expert, LoRA on expert only.
- [~] 7. (dropped) Repeat 2–4 on π0.5.
- [x] 8. (done for things_v2, see the two-seed table at the end) Final test-set table (all models vs the "hold still" baseline) and report figures.

## If new data is recorded

- Second object, including episodes with both objects on the table and the instruction naming one: tests whether the model reads the text; train-on-fish / test-on-new-object transfer.
- D435 turned to the table plus a short marker calibration: draw the plan on the external image.

## Findings so far

- Val flow-matching loss rises after ~1000 steps while the plan error in degrees keeps falling: the loss is not a good overfitting signal here; select checkpoints by plan error.
- Ablations (v3): the state input is the anchor (mean state: 16 deg error; 5 deg state noise: 4.0 deg at step 1). The image matters for the long horizon and the gripper (black image: 50-step error 4.75 -> 5.71 deg, gripper 7.9 -> 11.3 mm). Removing the text hurts (gripper error at step 1: 1.7 -> 8.2 mm), a wrong text hurts less: the constant prompt acts as context, not as a command. Stale images up to 0.5 s barely matter.
- Plan video: after the grasp the model does not predict the base rotation towards the plate; the wrist camera cannot see the plate at that moment.
- pi0.5 needs the gated google/paligemma-3b-pt-224 tokenizer: the user must accept the licence and run `hf auth login` in the container.
- ACT from scratch (`runs/act_v1`, 5000 steps, chunk 50): val plan error at step 5000 is 1.51 / 2.15 / 4.80 deg (1 / 10 / 50 steps). That is worse than SmolVLA at every horizon (relative actions: 0.36 / 1.45 / 4.53), and worse than standing still at 10 steps (1.42). With 79 episodes, pretraining matters.

## Stage 1: two-camera data (things_v2), decisions of 2026-12-12

- Dataset `lerobot/things_v2` (`scripts/build_v2.py`): wrist D405 + external D435, 30 Hz, frames 252 x 448.
- 8 episodes dropped: 7 with no grasp or release (fish2cam 153656, 153735, 155417; corn 162631, 163120, 163233, 170133) and 153601 (external camera in another place).
- 14 fish2cam episodes (161332..161804) were filmed after the external camera moved a little. They are kept as the split `shifted`, a natural camera-shift test, and are not used for training.
- Start not cut. A per-frame gray-world colour correction replaces the cut: the green cast lasts ~2.2 s, but the arm already moves at ~1.7 s.
- End: 1 s after the release, but the wrist camera stops earlier (median 0.6 s after the release), so the wrist recording sets the end.
- Grasp and release: grasp = first closing after an open period of at least 0.5 s, release = the next opening. The gripper starts open in some sessions and closed in others.
- Task text: 4 wordings per object; training episodes use the first 3, the 4th is held out.
- Splits per group: fish2cam val 8 / test 8; more_fish, more_pig, more_corn val 3 / test 5 each; the rest is train.
- Core runs (`scripts/run_core_v2.sh`): `core_wrist` (wrist only) and `core_2cam` (wrist + external). Both use relative actions, LoRA r16 on the VLM attention + the full action expert, light augmentation (brightness/contrast, ±4 px shift, no hue change), and 5000 steps.
- Core metrics (`scripts/eval_core.py`): A, which object the plan heads to under each of the 3 commands (3x3 matrix, balanced accuracy); B, place-point error vs the mean train place point; C, an external-frame swap. Object positions come from `scripts/object_xy.py` (colour blobs plus a table homography fitted on grasp points; leave-one-out error ~5 cm, mostly because long objects are not grasped at their centre).

### Night of 2026-12-12/13 (autonomous; Fable reviews each step)

- Layout leak (`scripts/layout_leak.py`, 77 more_* episodes): the demonstrated object is predicted from the three object positions alone with leave-one-out kNN accuracy 0.77 and logistic regression 0.57 (majority class 0.36). Each object's episodes were filmed in one session with similar layouts, so the image gives away the target and the policy can ignore the command. A command-following claim needs the same layout filmed with different commands.
- core_wrist at step 1000: the plan ignores the command (balanced accuracy 0.37 early, 0.30 on approach; chance 0.33), although the rule finds the right object on the demonstrated chunks 0.89–0.91 of the time.
- eval_core.py v3: a "decision" window around the motion onset (headline); the same start noise for the 3 commands, plus a second noise draw (command spread vs noise spread); C uses sum over sum and donors more than 80 mm away; B2 for fish2cam also scores the angle to the nearer of 2 plate clusters.
- Night queue (`scripts/night_queue.sh`, after `final_core.sh`): counterfactual commands on train scenes for core_wrist and core_2cam, then `core_2cam_bal`, `core_wrist_bal` and `core_2cam_more` (more_* only). The _bal runs use reweighted sampling: more_* pre-grasp frames x3, objects balanced, fish2cam x0.5, wording redrawn per item.
- Fable review 5 (2026-12-13), acted on: rewording control and signed shift added to A; layout-ambiguity weights `LAYOUT_W=1` (pre-grasp weight 1 + 6(1 − p_kNN)); all runs compared at the fixed step 5000; A also at step 1000; queue order 2cam_bal, 2cam_more, wrist_bal.
- The recordings start while the arm is already moving: motion onset is at frame 0 in almost all episodes, so there is no "arm still, target not chosen" moment, and the decision window is the first 0.3 s. The wrist camera sees all three objects at the start.
- core_wrist step 5000, val, decision window: changing the object word moves the plan end by 36 mm, rewording the same command moves it by 38 mm, and a different noise draw by 14 mm. The shift towards the named object is 1.5 mm [−12, 15]. Balanced accuracy 0.39 [0.29, 0.49]. The text changes the plan, but not by its meaning: no grounding of the object word.
- core_2cam ran with batch 40 x 8000 steps; batch 64 and 48 ran out of memory with two cameras. Both runs are evaluated at the last checkpoint. core_wrist ran 5000 steps with batch 64, so it saw about the same number of samples.
- Val joints @1 / @10 / @50 at the end: core_wrist 0.34 / 1.43 / 4.46 deg, core_2cam 0.31 / 1.35 / 3.97 deg. Gripper @10: 2.91 vs 2.58 mm.
- A, decision window, val: balanced accuracy is 0.39 [0.29, 0.49] for wrist and 0.40 [0.31, 0.50] for 2cam. The shift towards the named object is 1.5 and 2.6 mm, and both CIs include 0. Neither model grounds the object word. core_2cam goes to the pig in about 0.6 of the plans, whatever the command. With the held-out wording, accuracy is 0.47 and 0.42. Train scenes: 0.35 and 0.36, with a shift towards the named object of 5 mm (CI above 0).
- At step 1000 the command moves the plan less than the noise does. By the last step the command spread is about 3 times the noise spread. Training makes the model more sensitive to the text, but not to its meaning.
- B, val, 17 episodes: place error is 52.6 mm [36, 70] for wrist and 32.8 mm [23, 44] for 2cam (hold 73, mean place 158). B2, the heading to the plate after the grasp: 19 deg [11, 29] for wrist and 12 deg [7, 19] for 2cam (mean-place direction 24, demonstration 3). The external camera helps to place.
- C, 2cam: with the external frame from a donor episode, 31% [23, 38] of the plan shift points towards the donor place point (shifted split: 13%). The external image changes the place point, partly towards the donor plate.
- Shifted split (external camera moved): place error 235 mm for wrist and 171 mm for 2cam, both worse than hold (98). Neither generalises to these sessions.
- Figures: `media/fig_core_command.png`, `media/fig_core_heading.png`.
- Fable review 6 (2026-12-13), acted on:
  - paired bootstrap of 2cam − wrist on the same val episodes: place error −19.8 mm [−33, −8], 2cam better in 13/17; heading −7.3 deg [−16, −1]; fish2cam 61 → 29 mm;
  - a rewording control with a trained wording;
  - a same-episode C control;
  - whole plan paths are now saved;
  - night queue v4 (`scripts/night_queue_v4.sh`): evaluate core_2cam_bal, run the controls, then core_wrist_b40 (batch 40 × 8000, the core_2cam schedule) instead of core_wrist_bal, then core_2cam_more only if core_2cam_bal follows the command.
- core_2cam_bal (reweighted sampling, wording redrawn per item), last checkpoint: val joints 0.31 / 1.30 / 3.77 deg (core_2cam 0.31 / 1.35 / 3.97); val loss 0.119 vs 0.149.
- A, decision window, val: balanced accuracy 0.41 [0.32, 0.50]. A trained rewording (wording 1) moves the plan by 3.7 mm. The object word moves it by 38.9 mm, the noise by 9.4 mm. The shift towards the named object is 2.3 mm [−9, 13]. In wrist and core_2cam, a trained rewording moved the plan by 41–51 mm: a fixed wording per episode makes the model sensitive to the wording. Redrawing the wording removes that sensitivity.
- What the object word does (`scripts/word_offset.py`, `scripts/word_prior.py`): it shifts the plan by a fixed vector in the robot frame, about the same in every scene. On val, core_2cam_bal moves the plan by (5, −27) mm for "fish" and by (−4, 24) mm for "corn". This fixed part explains 72% of the command variance (core_2cam 56%, wrist 43%). On train scenes, the word shifts the plan towards the object's mean training position by 8.7 mm [3.4, 13.6]. It shifts the plan towards the object in the image by only 2.8 mm [−1.2, 7.2]. The word acts as a bias, not as a reference to the object seen.
- B, val: core_2cam_bal 27.5 mm [20, 36], heading 10.4 deg.
- C with the same-episode control: the donor frame moves the place by 111 mm [74, 147] (core_2cam). The same-episode frame from another phase moves it by 19 mm [15, 23], −2% towards the donor. The arm in the frame does not explain C. The external image changes the place point, partly towards the donor plate.
- Figures: `media/fig_topdown_command.png` (core_2cam_bal), `media/fig_topdown_command_wrist.png`, `media/fig_topdown_place.png` (fish2cam, after the grasp: wrist vs 2cam vs 2cam_bal), and `media/fig_core_command.png` and `media/fig_core_heading.png` for 3 runs.
- Review 7 checks:
  - out-of-sample word offsets: train → val share 0.61 [0.50, 0.74] for core_2cam_bal, 0.46 for core_2cam, 0.39 for wrist (`scripts/word_offset_cv.py`);
  - demo positive control: demo paths head to their own object (+68 mm, 89% of frames);
  - queue v5: C with the donor's first frame, then a second seed of core_2cam and of core_wrist_b40.
- core_wrist_b40 (wrist only, batch 40 × 8000 steps, the core_2cam schedule): val joints 0.32 / 1.39 / 4.40 deg, gripper 2.83 mm. A val: balanced accuracy 0.43 [0.32, 0.53], shift towards the named object 1.9 mm [−13, 18]. B val: place error 51.8 mm [35, 69], heading 19.0 deg. Shifted: 236 mm.
- The longer schedule does not help the wrist-only model: core_wrist_b40 − core_wrist place error −0.7 mm [−5, 3], heading −0.3 deg [−1.5, 1.0].
- The camera comparison is now schedule-matched (same batch and steps, one seed each; `scripts/cmp_runs.py`): core_2cam − core_wrist_b40 place error −19.1 mm [−32.5, −7.5], 2cam better in 15/17; heading −7.0 deg [−15.9, −0.8], 9/17. Shifted split: −64.5 mm [−81, −47], 13/14.
- Figures re-rendered with core_wrist_b40 as the wrist baseline: `media/fig_core_command.png`, `media/fig_core_heading.png`, `media/fig_topdown_place.png`.
- C with the donor's first frame (`--donor_phase start`, the donor arm is still far from its plate): core_2cam shift 95 mm [68, 121], 23% [16, 30] towards the donor place point; core_2cam_bal 92 mm [63, 123], 22% [14, 31]. With the donor frame near its place: 111 mm, 31% and 102 mm, 28%. The same-episode control: 19 and 24 mm, −2%. Most of the effect stays when the donor arm is not at the plate, so the external image changes the place point partly towards the donor plate, and not only through the arm. The same-episode control used frame 0 as a fallback in 2 of 14 episodes.
- Sanity check: core_wrist and core_wrist_b40 have different checkpoints and do not see the external camera. Their per-episode place errors correlate at 0.97, and differ by up to 26 mm on one episode. The two wrist runs act as a quasi-replicate: the run-to-run change (~1 mm on average) is small next to the 19 mm camera effect. (Superseded: the proper wrist seed-to-seed change is −3.7 mm [−7.0, −0.6]; seed noise ≤ 4 mm vs a ~19 mm effect.)
- Camera gain by group (core_2cam − core_wrist_b40, place error): fish with 2 plate positions −27 mm [−51, −6], 6/8; 3 objects with fish −28 mm, 3/3; with pig −5 mm, 3/3; with corn −2.5 mm, 3/3. The heading gain comes from fish2cam (−13 deg, 5/8); in more_corn the heading is slightly worse (+1.5 deg).
- Main camera figure: `media/fig_core_place_paired.png` (per-episode place error, wrist on x, wrist + external on y). Labels in all figures now say that all runs use batch 40 × 8000 steps.
- The shifted split is a limitation, not support: both models are worse than hold there.
- Queue v6 (`scripts/night_queue_v6.sh`, replaces the tail of v5 while core_2cam_s2 trains): evaluate core_2cam_s2, then the test split once (A, B, C at wording 0) for core_wrist_b40, core_2cam, core_2cam_bal and core_2cam_s2, then core_wrist_b40_s2.
- Queue v6 waited for the core_2cam_s2 processes with `kill -0`. They stayed as zombies, because PID 1 in the container does not reap orphans, so the GPU was idle from 08:05 to 10:12. The fix checks the process state instead.
- core_2cam_s2 (second training seed, eval seed 0): val joints 0.31 / 1.33 / 3.95 deg (seed 1: 0.31 / 1.35 / 3.97). A val: balanced accuracy 0.43 [0.35, 0.51], shift towards the named object 1.6 mm [−8, 14], command spread 35 mm, noise 11 mm, trained rewording 47 mm. B val: place error 31.5 mm [22, 42], heading 11.5 deg. C: donor shift 118 mm [79, 158], 33% [24, 40] towards the donor; same-episode control 19 mm, −2%.
- The camera effect replicates on the second seed: core_2cam_s2 − core_wrist_b40 place error −20.3 mm [−33.9, −8.6], better in 13/17; heading −7.5 deg [−16.2, −1.4]. Seed to seed (core_2cam_s2 − core_2cam): −1.3 mm [−4.2, 1.7].
- Test-split analysis, fixed before the test files are read (Fable review 9):
  - primary: place error, mean of the core_2cam seeds minus core_wrist_b40 (later minus the mean of the wrist_b40 seeds), paired bootstrap CI over episodes, number of episodes better out of 23, exact sign test;
  - secondary: heading; A balanced accuracy and shift towards the named object; C donor shift and share towards the donor; per-group split;
  - every run is reported next to val, core_2cam_bal included; no reruns, no other wordings, no dropped episodes, no val + test pooling in the headline; if test disagrees with val, both are reported;
  - checks: n = 23, the group mix, the C fallback count.
- Wording for C (review 9): "the external image changes the place point, partly towards the donor plate", not "the model reads the plate position".
- Frozen camera analysis on val (`scripts/camera_effect.py core_val_t0`): mean of the two core_2cam seeds 32.2 mm vs core_wrist_b40 51.8 mm; per-episode difference −19.7 mm [−33.2, −8.0], better in 13/17, exact sign test p = 0.049 (borderline). Heading −7.3 deg [−16.1, −1.1], 10/17, p = 0.63. By group, place error: fish2cam −28.5 (5/8), more_fish −28.4 (3/3), more_pig −6.8 (3/3), more_corn −0.3 (2/3). The gain is mostly in fish scenes.
- Queue v7 (`scripts/night_queue_v7.sh`): after v6, the test split for core_wrist_b40_s2; the wait loop has a 5 h timeout.
- Test split, read once with the frozen analysis (`scripts/camera_effect.py core_test_t0`, 23 episodes for B, 15 for A, 18 for C):
  - primary, place error: mean of the 2cam seeds 26.7 mm vs core_wrist_b40 46.5 mm; difference −19.9 mm [−41.1, −2.5], better in 15/23, sign test p = 0.21. Seed to seed −1.1 mm [−2.9, 0.8]. core_2cam_bal 26.0 mm. Hold 65.8 mm, mean place 134 mm.
  - by group: fish2cam (2 plate positions) −55.8 mm, 7/8; more_fish −7.0, 4/5; more_corn +0.6, 2/5; more_pig +4.3, 2/5. On test the gain is almost all in the scenes where the plate position varies; elsewhere it is about 0.
  - heading: −8.6 deg [−17.8, −1.0], 14/23, p = 0.41; fish2cam −25.8 deg, 6/8.
  - A: balanced accuracy 0.37 [0.33, 0.41] wrist, 0.32 / 0.33 for the 2cam seeds, 0.32 for _bal (chance 0.33); shift towards the named object −0.5 to −4.8 mm, all CIs include 0. Rule accuracy on the demos 0.94. Command spread 25–29 mm, noise 10–11 mm; trained rewording 27–32 mm for the fixed-wording runs, 8.7 mm for _bal.
  - C: donor shift 113 / 110 mm (2cam seeds), 89 mm (_bal); 31%, 31%, 22% towards the donor. The same-episode control is larger on test, 35–42 mm, and used the frame-0 fallback in 7 of 18 episodes.
  - Test agrees with val in direction and size (−19.9 vs −19.7 mm), but the per-episode count is weaker (15/23, p = 0.21).
- (Superseded by the two-seed table below.) Headline (Fable review 10): the external camera lowers the mean place error by about 20 mm on both splits (val −19.7 mm [−33, −8], test −19.9 mm [−41, −2.5]). The gain is not uniform: 15/23 on test, sign p = 0.21. Secondary: the gain is concentrated in fish2cam (val −28.5, 5/8; test −55.8, 7/8). With one plate position it is −12 mm on val and −0.7 mm on test, so there is no reliable gain there. That the camera matters because the plate position varies is a hypothesis consistent with C, not a result.
- (Superseded by the two-seed numbers below.) Exploratory, pooled val + test (`scripts/pooled_groups.py`, bootstrap stratified by split; one wrist seed so far):
  - all 40 episodes: wrist 48.8 → 2cam 29.0 mm, −19.8 mm [−33.5, −8.3], 28/40, sign p = 0.017;
  - fish2cam 16: wrist 70.4 → 28.2 mm, −42.2 [−69, −17], 12/16, p = 0.08;
  - one plate position (more_*) 24: wrist 34.4 → 29.5 mm, −4.9 [−10.3, −0.2], 16/24, p = 0.15; more_corn +0.3 (wrist already 18 mm), more_pig +0.2, more_fish −15.0 (7/8);
  - post-hoc permutation test, fish2cam vs the rest (labels permuted within split): −37.3 mm, p = 0.002.
  - The wrist-only error is low in more_corn and more_pig (18 and 38 mm), so there is little to gain there.
- C, the same-episode control split by fallback: on test, the control with a frame from another phase (11 episodes) moves the place by 32–35 mm (donor 123–127 mm). The frame-0 fallback (7 episodes) moves it by 40–52 mm (donor 84–97 mm). On val: 18–19 mm vs 112–120 mm. Report "donor shift 110 mm vs 35–42 mm same-episode control; 7/18 controls used frame 0".
- `media/fig_core_place_paired.png` now has val and test panels, mean of the 2cam seeds, log axes.
- core_wrist_b40_s2 (second wrist seed): val joints 0.32 / 1.41 / 4.42 deg; A val balanced accuracy 0.43, shift towards the named object 3.2 mm [−8, 16]; B val place error 48.1 mm, heading 18.9 deg. Seed to seed (wrist): −3.7 mm [−7.0, −0.6].
- Final primary, two seeds on each side (mean of 2cam seeds − mean of wrist_b40 seeds, per episode):

  | split | n | wrist | wrist + external | difference [95% CI] | lower in | sign p |
  |---|---|---|---|---|---|---|
  | val | 17 | 50.0 | 32.2 | −17.8 [−31.0, −6.5] | 13/17 | 0.049 |
  | test | 23 | 47.4 | 26.7 | −20.7 [−43.4, −2.4] | 16/23 | 0.093 |
  | pooled (exploratory) | 40 | 48.5 | 29.0 | −19.5 [−34.0, −7.6] | 29/40 | 0.006 |

  By group (exploratory): fish2cam val −25.6 (5/8), test −59.1 (8/8), pooled −42.3 [−70, −17] 13/16; one plate position val −11.0 (8/9), test −0.2 (8/15), pooled −4.2 [−10.1, 0.6]. Heading: val −7.2 deg (10/17), test −9.2 deg (14/23).
- With one wrist seed the primary was val −19.7 / test −19.9 mm. With two it is −17.8 / −20.7 mm: the conclusion does not change.
- The queue is finished (v7 done 12:05 UTC); the GPU is free.
- Robustness of the primary, exploratory (`scripts/robust_primary.py`, two seeds each side):
  - val: Wilcoxon p = 0.013; ratio of geometric means 2cam / wrist 0.70 [0.54, 0.87]; median difference −4.0 mm;
  - test: Wilcoxon p = 0.13; ratio 0.79 [0.59, 1.01]; median difference −3.2 mm;
  - pooled: Wilcoxon p = 0.004; ratio 0.75 [0.62, 0.89].
  - On test the mean gain is driven by 3–4 high-error fish2cam episodes: the ratio CI reaches 1 and the median gain is only 3 mm.
  - Post-hoc permutation test, fish2cam vs the rest, two seeds each side: −38.1 mm, p = 0.002.
- The group pattern differs by split: one plate position val −11.0 mm (8/9), test −0.2 mm (8/15).
- Figures made before the seeds: `fig_core_command.png` (val, seed 1; test balanced accuracy 0.32–0.37) and `fig_core_heading.png` (val, seed 1; heading is secondary, not significant by the sign test, so it is dropped from the defence set). `fig_topdown_place.png`: seed 1, the first 4 fish2cam val episodes. Episode 42 is kept as a failure case: no model heads to the plate.
- Results paragraph (Fable review 11): adding the external camera lowers the open-loop place-point error of the plan from 50.0 to 32.2 mm on val (−17.8 mm [−31.0, −6.5], lower in 13/17 episodes, sign p = 0.049) and from 47.4 to 26.7 mm on the test split, read once with a frozen analysis (−20.7 mm [−43.4, −2.4], 16/23, p = 0.093). Each side is the mean of 2 seeds with a matched schedule. On test the CI excludes 0, but the sign test does not reach 0.05, and the gain comes mostly from a few high-error fish episodes. In the exploratory pooled analysis the gain sits in the fish scenes with two plate positions (−42.3 mm, 13/16). With one plate position it is −4.2 mm [−10.1, 0.6], so plate variation as the mechanism is a hypothesis. Swapping the external frame moves the place point by about 110 mm, partly (22–33%) towards the donor plate. No model grounds the object word: balanced accuracy is 0.32–0.43 (chance 0.33), the shift towards the named object has a CI that includes 0 in every run, and the word acts as a fixed offset. Limitations: offline plans, no robot rollouts, 40 episodes, 2 seeds, the layout reveals the target, and both models fail on the shifted-camera split.
- Defence slides (Fable review 11): 1 task, data, two cameras, splits, offline metric; 2 layout leak; 3 negative result on the command (matrix + top view, word = fixed offset); 4 primary result (`fig_core_place_paired.png` + two-seed table); 5 where the gain is (group table + fish2cam top view); 6 frame swap C with the control; 7 limitations and the data to record next (same layout, different commands).
- Correction (2026-12-13, while making the deck): `towards_donor_frac` in eval_core is the summed projection of the shift on the donor direction divided by the summed distance between the two place points. So "31%" means the place point moves 31% of the way to the donor plate, not "31% of the shift points towards the donor". Of the shift itself, 95–96% lies along the donor direction on val (core_2cam 107 of 111 mm), 80–89% on test, 83–84% with the donor's first frame. The control frame moves the place by −8 to +10 mm along that direction. C is stronger than written above: the external image moves the place point almost straight towards the plate it shows, about a third of the way.

### Defence deck (2026-12-13)

- Deck: Slides artifact "Fine-tuning SmolVLA with a second camera: what was measured" (English, 29 slides, videos embedded). Sources in `deck/project/`; figures from `scripts/figs_en.py`, videos from `scripts/scene_video.py` and `scripts/data_media.py`.
- New result found while preparing the deck (exploratory, after the test split was read): the share of command-test plans that head to the object the human took. Test: 76–89% with the matching command and 75–83% with another command (all five runs). Validation: 0.39–0.56 with the matching command and 0.19–0.46 with another. On test the plan follows the scene, not the word; on validation the matching command raises the share in four runs, a weak hint with 9 scenes.
- Corrections found by the deck reviews:
  - balanced sampling weights three-object frames up to 0.5 s after the grasp by 1 + 6(1 − p_layout), i.e. 1 to 7 (LAYOUT_W=1), instead of the plain ×3;
  - the test-split rewording spread (27–32 mm) uses the held-out wording 3 (eval_core default), not a trained one;
  - the layout-leak analysis covers 77 of the 85 three-object episodes (8 with an undetected object);
  - the "rule accuracy on demos" for the decision window is 0.89 on val and 0.94 on test (from the eval JSONs);
  - shifted split with two seeds per condition: wrist-only 234.6, two-camera 172.8 mm, −61.8 mm, 14/14 better;
  - the raw clip used earlier (session 103300) was recorded before the D435 faced the table and showed a person's face; replaced by dataset episode 153.
- Review rounds on the deck: round 1, three blind reviewers (examiner, first-time reader, editor) plus a fact-check against this file; round 2, two new blind reviewers.
- Input ablation (2026-12-13, `eval_core.py --ablate`, validation, place error, mean of two seeds per condition): two-camera policy 32.2 mm; external image blacked out 92.2; wrist image blacked out 58.8; both 154.3; empty command 31.8. Wrist-only policy 50.0; wrist image blacked out 157.7; empty command 49.6. Hold still 73.0. Placing depends on the images, not on the text; the two-camera policy relies on the external image (worse than the wrist-only policy and than holding still without it). Heading after the grasp, two-camera: 12 → 30 deg without the external image.
- Deck v2 (20 slides, `deck/project/`, old slides in `deck/v1_slides/`): experiments framed as input ablations, uniform figures from `scripts/figs_deck.py`, a cross-model table with columns for π0.5 and a third VLA (planned).

### Deck v3 (2026-12-13)
- Slides are generated by deck/gen_v3.py (section bar, figure + Question/What we did/How to read/Result, takeaway strip). Figures from scripts/figs_deck.py at 10 x 6.4 in. v2 slides archived in deck/v2_slides/.
- Data slide 5: 188 recorded = 99 fish2cam + 89 three-object; 8 dropped (gripper log or camera elsewhere); 14 camera-moved fish episodes kept apart (first-frame drift 40 vs 7-14). fish2cam place points change between blocks of episodes (two plates on the table), not just two fixed places.

### Synthetic re-layout experiment (night of 2026-12-13/14)

- Cues that give the target away in the three-object scenes (5-NN leave-one-out, one cue at a time, `figs_deck.py fig_leak`): plate position (human release point) 0.79, object positions 0.77, robot start joint angles 0.56; chance 0.33. Fish scenes: a plain plate and a cross plate; the fish always goes onto the cross plate.
- Idea: for pre-grasp external frames, cut the objects and the plate out (SAM 2 small, facebook/sam2.1-hiera-small), fill from a clean table (per-time median over all episodes, brightness matched), paste the three objects so that each of them in turn sits at the human's destination (the command names it), the other two and the plate elsewhere. Wrist image black before the grasp (WRIST_GATE=1 in training, --wrist_gate in eval_core.py), else the wrist view reveals the original layout. Scripts: synth_build.py, synth_eval.py, train_cached.py (SYNTH, SYNTH_P, SYNTH_Q, SYNTH_REAL, WRIST_GATE, PEFT_TRAINABLE), synth_ft.sh, synth_v2.sh.
- v1 data (655 images; distractors at grasp spots of other groups; plate moved; frames up to the arm 130 mm from an object): core_2cam_bal fine-tuned 2500 steps (core_2cam_bal_synth). Real frames with wrist gate, decision window: val 0.40 [0.32, 0.48] vs core_2cam_bal 0.30; test 0.29 vs 0.32; place error unchanged (27.4 / 24.7 vs 27.2 / 25.5 mm). Held-out synthetic frames: 0.33 (val, 30) and 0.22 (test, 180). Even on its synthetic TRAIN frames 0.36, and 64% of plans for a non-target command still go to the destination: the model found the destination without the word. Fable review named the shortcuts: the target sits on its own fill patch; distractors from other sessions leave the target in its session's zone; frames after the motion onset show the direction of the arm.
- v2 data (synth_build.py now): masks from one bright reference frame per episode (early frames are dark: camera warm-up), plate by box prompt, a fill patch under every pasted item plus a decoy, positions from object spots of all episodes with footprint overlap checks, frames 0..motion onset + 10, target scale 0.75..1.33. Leak check on its positions: 5-NN 0.33 (n 27 episode-variants). Only 15 of 77 episodes yield images (289; train 164); runs core_2cam_bal_synth2 and matched control core_2cam_bal_ctrl2 (same frames, real images), 2500 steps each.
- Note: training a loaded PEFT policy saves only the adapter; config.json is copied from core_2cam_bal (done in synth_v2.sh).
- v2 results (2026-12-14 00:07 UTC). Real frames, wrist gate, decision window, command balanced accuracy: synth2 val 0.389 [0.352, 0.444], test 0.312 [0.272, 0.344]; ctrl2 val 0.380 [0.269, 0.500], test 0.291 [0.251, 0.323]. Shift towards the named object: synth2 5.0 / −4.3 mm, ctrl2 3.8 / −7.0 mm, every interval includes 0. Place error: synth2 27.9 / 24.9, ctrl2 28.2 / 25.1 mm. Held-out v2 synthetic frames (balanced acc / share of other-command plans that go to the true destination): synth2 val 0.28 / 0.65, test 0.289 / 0.693; ctrl2 0.267 / 0.88, 0.302 / 0.673; core_2cam_bal 0.327 / 0.62, 0.311 / 0.407; v1 synth 0.32 / 0.93, 0.333 / 0.70 (n = 50 val, 75 test).
- Reading (Fable review 12): no detectable effect; synth2 = ctrl2 on real and synthetic frames. The cause is not established. The leak check covers only object and plate positions; the arm state and early motion still point to the true destination (65–88% of other-command plans go there, where a model with no cue at all would give about 33%). The target is pasted on the original target's pixel, so the action labels stay valid. The command metric was never validated on a model known to follow commands (the rule itself is 89 / 94% right on the human's paths). Decision: no more GPU training on synthetic data; one inference-only check (synthetic train frames and the spread of plan ends between commands), synth_v2_check.sh.
- Inference-only check (synth_v2_check.sh, synth_eval.py now also reports `command_end_spread_mm`, the mean distance between the plan ends of the three commands under one noise). Train / val / test synthetic frames, balanced acc / other-command-to-destination / spread mm: synth2 0.339 / 0.89 / 22.9, 0.28 / 0.65 / 44.5, 0.289 / 0.69 / 42.3; ctrl2 0.313 / 0.83 / 48.8, 0.267 / 0.88 / 60.0, 0.302 / 0.67 / 47.3; core_2cam_bal 0.370 / 0.41 / 45.1, 0.327 / 0.62 / 47.6, 0.311 / 0.41 / 29.4. synth2 is at chance even on its own training frames, and on them the word moves its plan half as much as in the control: it learned to ignore the word rather than memorise. Likely reason: the three variants of one base frame share the robot state and the recorded action chunk, so the state alone fits the action. Image editing cannot change the recorded motion; command-dependent supervision needs real recordings of the same scene with each command.
- Fable review 13 of the slide: the causal story is not measured (ctrl2 also sends 83% of other-command plans to the destination on these frames; the spread collapse is on training frames only, 42 vs 47 mm held out). Slide 18 states "no detectable effect (164 training images, one run)" and gives the shared arm pose and motion as a likely, untested reason. Deck v3.8 published (24 slides, version 1797207507-6911). The synthetic line is closed; the next step is real recordings of the same scene with each command.

### Deck v5 (2026-12-15)
- 20 slides; removed the geometry slide, stage-0 and all-runs appendix, corrections log. Section 3 order: camera gain (dumbbell per episode, d_paired2), per-scene gain (d_groups2, val+test pooled with per-split table), camera video, input ablation, frame swap. Text effect redrawn as d_text2 (noise 11, object word 34, rewording 47 mm; balanced run 9 / 39 / 4). Videos re-rendered without the current-position dot (vid_camera_v4, vid_command_v4b); "operator" instead of "human" in all figures.
- Per-scene gain with both cameras (wrist-only → both, episodes better): fish scenes val 53 → 28 (5/8), test 88 → 29 (8/8); three objects with fish val 68 → 39 (3/3), test 36 → 29 (4/5); pig 59 → 55 (3/3), 23 → 28 (2/5); corn 14 → 15 (2/3), 18 → 20 (2/5).

### Camera calibration for the plan drawings (2026-12-15 night)
- The old drawing mapped robot xy through the table homography of object_xy.py: 49 of 148 RANSAC inliers, median residual 55 mm, p90 170 mm, and no height. Drawn plans started up to ~15 cm from the visible gripper. Cause: the external camera sat differently in the fish sessions and in the three-object sessions (~30 px shift), and one homography was fitted on both; height was dropped.
- Fix (calib_frames.py, calib_fit.py): gripper fingertip midpoint marked by hand on 10 frames (camera A: fish sessions, eps 9, 53) and 20 frames (camera B: three-object sessions, eps 108, 117, 126, 153), paired with the learned-FK gripper xyz. Pinhole, fx = 323 px fixed (fx 280 to 420 changes the error by < 0.5 px), principal point at the centre, pose by solvePnP + LM. Mean error A 5.4 px, B 7.5 px; leave-one-episode-out A 9 / 19 px, B 6 to 13 px (448 × 252 frame; about 2 to 4 cm). Saved in /storage/fish_vla/viz/calib/cams.json.
- scene_video.py now draws plans in 3D with --cams; command-mode object positions = colour blob → table plane at the grasp height through the same camera (the fish blob of ep 126 set by hand: 330, 178). The scores (place error, command test) are unchanged: they are computed in robot coordinates with the old object positions.
- A camera-vs-joint lag check (sync_check.py) found no consistent offset (best lags −22 to +5 ticks, weak correlations).
- Deck v6 published (version 1797288410-a82e).
- Deck v7 (2026-12-15 morning, version 1797318091-0eec): by the user's choice the plans are drawn on the table under the gripper again (scene_video.py --flat: height replaced by the gripper height at the grasp), but through the calibrated camera, so the lateral offset is gone. Videos vid_camera_v7, vid_command_v7.

## Team alignment and deck v9 (2026-12-16 night)
- Teammates' work (nabo:~/vla, read only): OpenVLA-7B LoRA and TurboVLA 0.2B on the same raw recordings; common split = fish_anton_artem 79/10/10 sessions (OpenVla/data/fish-d405-100ms/sessions_by_split.json); series study_20261214: holdout-fish/pig/corn, all-objects, paired-both, paired-wrist, old-wrist. Metric: per-axis MAE of the joint change over 100 ms (rad), gripper 0..1 (raw/66640), baselines incl. median_joints_hold_gripper. TurboVLA series weights deleted after scoring.
- SmolVLA on their splits (scripts/make_team_splits.py -> lerobot/team_<exp> symlink roots; team_queue.sh; seed 42; ~9 epochs; best by val joints@50): eval_compare.py (team metric + horizon + baselines + sign + cost). team_tables.py builds the table (TurboVLA = chunk index 0; OpenVLA paired rows without broken recording paired/session_20261212_153656, which our build dropped).
- Results, test gain over own strongest constant (SmolVLA / TurboVLA / OpenVLA): common -6 / +7 / +3 (val -9 / +13 / -7); all-objects +2 / +8 / +13; new fish -17 / +3 / +12; new pig -52 / +6 / -1; new corn -21 / -1 / -15; paired-both +6 / (-33 incl. broken) / +13; paired-wrist +2 / (-81) / +4. New object on all its recordings: SmolVLA -30 / -37 / -35, OpenVLA -1 / -1 / -20. SmolVLA over its plan, common test: -28% at 33 ms, -6% at 100 ms, +11% at 0.33 s, +41% at 1.7 s.
- Word test on the teammates' grounding frames (smol_grounding.py, openvla_grounding_summary.py; ties as chance, recording bootstrap), all-objects, 48 held-out frames / 17 recordings: OpenVLA right word closest 0.31 [0.18, 0.48], gap 0.47 [-1.30, 2.41] mrad; SmolVLA 0.50 [0.33, 0.66], gap 0.75 [0.34, 1.13] mrad. Time mapping check: our labels differ from theirs by 0.23-0.26 mrad (scale 16 mrad).
- Deck v9 (25 slides, generator deck/gen_v3.py + team_text.json), two Fable reviews applied, published 1797397290-1eef. Second seed (1234) on paired-both and common running.
