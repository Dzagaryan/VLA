"""Deck v4: 15 slides, one comparison of three models, short SmolVLA part. Reuses the data helpers of gen_v3.py."""
import json, os, re as _re

SCR = "/private/tmp/claude-501/s/855505978481/scratchpad"
_src = open(f"{SCR}/gen_v3.py").read()
_head, _write = _src.split("# ---------------------------------------------------------------- write", 1)
exec(_head)
slides.clear()

SECS = ["Task and data", "Three models", "SmolVLA analysis", "Command following", "Summary"]


def num(x, d=1):
    return f"{x:.{d}f}"


def pct(x):
    if round(x * 100) == 0:
        return "0%"
    return f"{x * 100:+.0f}%".replace("-", "−")


def g(m, key):
    r = trow(key, m)
    return r


def side(*items):
    return "".join(items)


def P(t, cls="", style=""):
    c = f' class="{cls}"' if cls else ""
    s = f' style="{style}"' if style else ""
    return f"<p{c}{s}>{t}</p>"


def H(t):
    return f'<h4 style="margin-bottom:6px">{t}</h4>'


# ---------------------------------------------------------------- 1 title
S("title", None, """
<p style="font-size:28px;color:#4F5A68;margin-bottom:22px">Planning Algorithms in AI · final project · Skoltech, December 2026</p>
<h1 style="max-width:1500px">Imitation learning on a robot arm</h1>
<p style="font-size:38px;line-height:1.3;margin-top:22px;max-width:1500px;color:#4F5A68">Three vision-language-action models fine-tuned on our pick-and-place demonstrations</p>
<table class="t" style="margin-top:48px;max-width:1150px;font-size:28px">
<tr><th>Team member</th><th>Contribution</th></tr>
<tr><td>[name]</td><td>[dataset role]; SmolVLA</td></tr>
<tr><td>[name]</td><td>[dataset role]; TurboVLA, three-model comparison</td></tr>
<tr><td>[name]</td><td>[dataset role]; OpenVLA</td></tr>
</table>""", "All results are offline: a model sees a recorded frame and predicts what the operator did next. Nothing was run on the real robot.")

# ---------------------------------------------------------------- 2 task and approach
S("task", 0, f"""
<h2>Task and approach</h2>
<div class="cols" style="gap:56px">
<div class="col" style="flex:1;gap:26px">
{P("A 6-joint arm picks up the object named in a text command (fish, pig or corn) and puts it on the plate with the cross. We teach it from human demonstrations by fine-tuning pretrained vision-language-action (VLA) models.", style="font-size:30px")}
<div>{H("Plan")}
<ol style="font-size:29px;line-height:1.45">
<li>Record teleoperated demonstrations with a wrist and an external camera.</li>
<li>Fine-tune three VLA models on the same recordings.</li>
<li>Score all three offline on held-out recordings with one metric.</li>
<li>Test what they rely on: horizon, new object, camera, command.</li>
</ol></div>
</div>
<div class="col" style="flex:1;gap:22px">
<img class="fig" src="{B(IMG['raw_still'])}" alt="Two camera views of one demonstration: the wrist camera close to the pig, the external camera showing the arm, the objects and the cross plate" style="width:820px;height:256px;object-fit:contain">
<table class="t" style="font-size:27px">
<tr><th colspan="2">Behaviour cloning</th></tr>
<tr><td>input</td><td>two camera images, joint angles, command</td></tr>
<tr><td>output</td><td>future joint and gripper targets</td></tr>
<tr><td>training</td><td>supervised: match the demonstrated actions</td></tr>
<tr><td>evaluation</td><td>offline: compare with the recorded motion</td></tr>
</table>
</div></div>""", "Behaviour cloning fits the policy to expert actions and treats frames as independent. Offline scores miss distribution shift: in closed loop small errors take the arm to states the expert never visited. Action chunks (several future steps at once) reduce the number of decisions but do not remove this. DAgger would fix it but needs the robot.")

# ---------------------------------------------------------------- 3 data
S("data", 0, f"""
<h2>Datasets</h2>
<img class="vid" src="{B(IMG['raw_still'])}" data-video="{B(IMG['raw_vid'])}" alt="Video of one demonstration from the dataset: wrist camera on the left, external camera on the right; the arm picks up the pig and puts it on the plate" style="width:1720px;height:420px">
<div class="cols" style="margin-top:26px;gap:48px;align-items:flex-start">
<table class="t" style="font-size:28px;flex:1.6">
<tr><th>set</th><th class="n">recordings</th><th>cameras</th><th>scene</th></tr>
<tr><td>old fish scenes</td><td class="n">99</td><td>wrist</td><td>fish onto a plate</td></tr>
<tr><td>fish scenes</td><td class="n">99</td><td>wrist + external</td><td>fish, plain plate, cross plate</td></tr>
<tr><td>three-object scenes</td><td class="n">89</td><td>wrist + external</td><td>fish, pig, corn; the command names one</td></tr>
</table>
<div class="col" style="flex:1;gap:14px;font-size:27px">
{P("Teleoperated, 30 Hz, 6 to 10 s each.")}
{P("Recorded: 6 joint angles, gripper opening, both camera images.")}
{P('4 command wordings per object, e.g. "put the pig on the plate".')}
</div></div>""", "Wrist camera RealSense D405, external camera D435, frames stored at 448 x 252. In the old fish scenes the external camera pointed at the ceiling, so only the wrist view is used there. The clip is a validation demonstration in real time.")

# ---------------------------------------------------------------- 4 models
S("models", 1, """
<h2>Models</h2>
<table class="t" style="font-size:27px">
<tr><th style="width:250px"></th><th>SmolVLA</th><th>TurboVLA</th><th>OpenVLA</th></tr>
<tr><td>size, start point</td><td>0.45B, smolvla_base</td><td>0.2B, LIBERO checkpoint</td><td>7B, openvla-7b</td></tr>
<tr><td>inputs</td><td>both images, joint angles, command</td><td>both images, joint angles, command</td><td>both images stacked into one, command; <b>no joint angles</b></td></tr>
<tr><td>output</td><td>50 steps of 33 ms (1.7 s)</td><td>12 steps of 100 ms (1.2 s)</td><td>one step of 100 ms</td></tr>
<tr><td>fine-tuning</td><td>LoRA on the language model, action head in full</td><td>all weights</td><td>LoRA, actions as tokens</td></tr>
<tr><td>training</td><td>batch 40, 9 to 11 epochs</td><td>batch 32, 3 to 7 epochs</td><td>batch 16, 1 to 3 epochs</td></tr>
<tr><td>inference</td><td>0.2 to 0.27 s per plan, 2 GB</td><td>31 ms, 0.9 GB</td><td>about 6 actions/s, 15 GB</td></tr>
</table>""", "SmolVLA: SmolVLM2 vision-language model (16 layers, frozen, LoRA rank 16 on attention) plus an action expert trained in full that turns noise into a 50-step plan by flow matching; it is trained on offsets from the current joint angles. TurboVLA trains all weights with an L1 loss on its 12-step chunk. OpenVLA predicts discretised action tokens with cross-entropy and keeps the language model frozen with LoRA adapters. SmolVLA inference was measured on a shared L40; TurboVLA and OpenVLA numbers are from their papers (RTX 4090).")

# ---------------------------------------------------------------- 5 experiment 1: shared split
_c = {m: g(m, "common/test") for m in MODELS}
_v = {m: g(m, "common/val") for m in MODELS}
_rows = "".join(f'<tr><td><b>{m}</b></td><td class="n">{num(_v[m]["joints_mrad"])}</td><td class="n">{num(_c[m]["joints_mrad"])}</td><td class="n">{num(_c[m]["baseline_mrad"])}</td><td class="n"><b>{pct(_c[m]["skill"])}</b></td><td class="n">{num(_c[m]["grip"], 3)}</td></tr>' for m in MODELS)
S("exp_common", 1, f"""
<h2>Next-motion prediction on a shared split</h2>
<div class="cols" style="gap:56px">
<div class="col" style="flex:0.85;gap:16px;font-size:28px">
{H("Setup")}
{P("Old fish scenes, wrist camera. The same 79 training, 10 validation and 10 test recordings for all three models.")}
{P("From a recorded frame, predict how the six joints move in the next 100 ms.")}
{P("Error: mean absolute difference from the operator's motion, in mrad (10 mrad ≈ 0.6°).")}
{P("Constant: always predict the median training motion.")}
</div>
<div class="col" style="flex:1.25;gap:18px">
<table class="t" style="font-size:27px">
<tr><th>model</th><th class="n">validation<br>error</th><th class="n">test<br>error</th><th class="n">test error<br>of constant</th><th class="n">gain over<br>constant</th><th class="n">gripper<br>error</th></tr>
{_rows}
</table>
{P("Errors in mrad. Gain = 1 − model error / constant error, on the same test frames. Gripper error on a 0 to 1 scale.", "cap")}
{P("All three are within 13% of the constant. On test the models differ by at most 1.3 mrad, about as much as the constants computed on each model's frames differ.", style="font-size:28px;margin-top:10px")}
</div></div>""", "Validation gains: SmolVLA −9%, TurboVLA +13%, OpenVLA −7%. SmolVLA is trained on whole 1.7 s plans; for the other two the 100 ms step is the first or only output. Checkpoints: SmolVLA and TurboVLA picked by validation, OpenVLA after one epoch. A second SmolVLA seed gives −8% instead of −6% on test. Labels: the teammates take the nearest telemetry sample, SmolVLA interpolates at 30 Hz; the two differ by 0.26 mrad on average.")

# ---------------------------------------------------------------- 6 experiment 2: fine-tuning
S("exp_finetune", 1, f"""
<h2>Pretrained vs fine-tuned</h2>
<div class="col" style="gap:20px">
{P("The same test frames of the shared split, scored once with the pretrained weights and once after fine-tuning on our recordings.", style="font-size:28px")}
<table class="t" style="font-size:29px">
<tr><th>model</th><th class="n">pretrained</th><th class="n">fine-tuned</th><th class="n">constant</th></tr>
<tr><td><b>TurboVLA</b>, joint error, mrad</td><td class="n">19.6</td><td class="n"><b>13.2</b></td><td class="n">14.2</td></tr>
<tr><td><b>TurboVLA</b>, gripper error</td><td class="n">0.56</td><td class="n"><b>0.065</b></td><td class="n">0.24</td></tr>
<tr><td><b>OpenVLA</b>, joint error, °<sup>*</sup></td><td class="n">1.41</td><td class="n"><b>0.70</b></td><td class="n">0.76</td></tr>
<tr><td><b>OpenVLA</b>, gripper error<sup>*</sup></td><td class="n">0.34</td><td class="n"><b>0.079</b></td><td class="n">0.31</td></tr>
<tr><td><b>SmolVLA</b></td><td class="n" colspan="3" style="text-align:left;color:#5F6875">not measured: the pretrained model expects another robot's 6-value state and action</td></tr>
</table>
{P("<sup>*</sup>OpenVLA scored with its own averaging over 4 frames, so the numbers differ slightly from the previous slide.", "cap")}
{P("Before fine-tuning both models are worse than the constant. Fine-tuning halves the joint error and makes the gripper prediction usable.", style="font-size:28px;margin-top:10px")}
</div>""", "TurboVLA pretrained = its LIBERO checkpoint, step 0; fine-tuned = step 1200, picked by validation. Longer training overfits: after 32000 steps the validation gain over the constant drops to +4%. OpenVLA pretrained = openvla-7b without adapter; fine-tuned = LoRA after one epoch. Gripper error = mean absolute error of the gripper reading on a 0 to 1 scale (raw units / 66640).")

# ---------------------------------------------------------------- 7 experiment 3: horizon
S("exp_horizon", 1, f"""
<h2>Error over the prediction horizon</h2>
<div class="split"><div class="figbox"><img class="fig" src="{B(IMG['horizon'])}" alt="Joint error against prediction horizon for SmolVLA and two constants on the common test split; the policy is close to the constants at 100 ms and far better at 1.7 s" style="max-height:640px"></div>
<div class="side" style="font-size:28px;gap:20px">
{P("<b>SmolVLA</b> (figure), common split: gain over the constant +11% at 0.33 s, +41% at 1.7 s.")}
{P("<b>OpenVLA</b> features with a regression head, 89 three-object recordings, error in mrad:")}
<table class="t" style="font-size:25px">
<tr><th></th><th class="n">100 ms</th><th class="n">300 ms</th><th class="n">500 ms</th></tr>
<tr><td>median motion</td><td class="n">13.7</td><td class="n">40.4</td><td class="n">65.4</td></tr>
<tr><td>keep current velocity</td><td class="n"><b>5.5</b></td><td class="n">25.6</td><td class="n">52.0</td></tr>
<tr><td>OpenVLA</td><td class="n">12.4</td><td class="n">34.8</td><td class="n">53.9</td></tr>
<tr><td>OpenVLA + joint angles</td><td class="n">6.1</td><td class="n"><b>23.2</b></td><td class="n"><b>40.2</b></td></tr>
</table>
{P("At 100 ms continuing the current motion beats every model.", style="margin-top:6px")}
</div></div>""", "SmolVLA figure: joint error in degrees (1° = 17.5 mrad). Baselines: hold still = current joint angles at every future step; median = current angles plus the median training motion over the same horizon. TurboVLA (validation): its gain is largest at 100 ms and gone by 1.2 s. OpenVLA table: a regression head trained on frozen OpenVLA features, cross-validated over blocks of recordings; keep current velocity = extrapolate the last 100 ms of joint motion. OpenVLA's own token decoder at 500 ms beat the median by 11.8% but not the velocity baseline (67.4 against 54.6 mrad).")

# ---------------------------------------------------------------- 8 experiment 4: held-out object
def _ua(m, o):
    return next((r for r in TT["unseen_all"].get(f"holdout-{o}", []) if r["model"] == m), None)


def _cellg(r, star=""):
    return f'{num(r["joints_mrad"])} <span class="g">({pct(r["skill"])})</span>{star}' if r else "–"


_rows = ""
for m in MODELS:
    allr = g(m, "all-objects/test")
    cells = []
    for o in ("fish", "pig", "corn"):
        if m == "TurboVLA":
            cells.append(_cellg(g(m, f"holdout-{o}/test"), "<sup>*</sup>"))
        else:
            cells.append(_cellg(_ua(m, o)))
    _rows += f'<tr><td><b>{m}</b></td><td class="n">{_cellg(allr)}</td>' + "".join(f'<td class="n">{c}</td>' for c in cells) + "</tr>"
S("exp_object", 1, f"""
<h2>Held-out object</h2>
<div class="col" style="gap:22px">
{P("Three-object scenes. Train on two objects, test on recordings of the third. Reference: all three objects in training.", style="font-size:28px")}
<table class="t" style="font-size:29px">
<tr><th>model</th><th class="n">all objects<br>in training</th><th class="n">fish<br>held out</th><th class="n">pig<br>held out</th><th class="n">corn<br>held out</th></tr>
{_rows}
</table>
{P("Joint error of the 100 ms motion in mrad; in brackets the gain over the constant. Held-out columns: all recordings of the held-out object. <sup>*</sup>TurboVLA: 3 test recordings per object only.", "cap")}
{P("With all objects in training every model beats the constant. On a new object the gain falls for every model, most for SmolVLA. Over its 1.7 s plan SmolVLA still beats the constant on the new fish (+31%), not on the new pig (−7%).", style="font-size:28px")}
</div>""", "Recording lists as in the teammates' study series. TurboVLA's weights for these splits were deleted after scoring, so it has only the 3-recording tests: +3% (fish), +6% (pig), −1% (corn). OpenVLA on the 3-recording tests: +12%, −1%, −15%; SmolVLA: −17%, −52%, −21%.")

# ---------------------------------------------------------------- 9 experiment 5: camera
S("exp_camera", 1, f"""
<h2>Wrist camera only vs both cameras</h2>
<div class="col" style="gap:20px">
{P("Fish scenes with two plates. Each model is trained twice on the same recordings: with the wrist image only and with both images. Scored on validation and test recordings, each recording weighted equally.", style="font-size:28px")}
<table class="t" style="font-size:29px">
<tr><th>model</th><th class="n">wrist only</th><th class="n">both cameras</th><th class="n">recordings better<br>with both</th><th class="n">p</th></tr>
<tr><td><b>SmolVLA</b>, 100 ms error, mrad</td><td class="n">16.1</td><td class="n"><b>14.8</b></td><td class="n">17 of 19</td><td class="n">&lt; 0.001</td></tr>
<tr><td><b>OpenVLA</b>, 100 ms error, mrad</td><td class="n">16.5</td><td class="n"><b>14.4</b></td><td class="n">14 of 20</td><td class="n">0.011</td></tr>
<tr><td><b>TurboVLA</b>, 100 ms error, mrad<sup>*</sup></td><td class="n">26.9</td><td class="n"><b>19.7</b></td><td class="n">–</td><td class="n">–</td></tr>
<tr><td><b>SmolVLA</b>, place error of the 1.7 s plan, mm</td><td class="n">50 / 47</td><td class="n"><b>32 / 27</b></td><td class="n">29 of 40</td><td class="n">0.049 / 0.093</td></tr>
</table>
{P("p: Wilcoxon test over recordings (sign test for the place error, validation / test). <sup>*</sup>TurboVLA: test only, including one broken recording (the gripper never closes). Place error: next slide.", "cap")}
{P("The external camera lowers the error of every model.", style="font-size:28px")}
</div>""", "SmolVLA rows: 19 recordings, the broken one left out; OpenVLA: 20 recordings, broken one included, Holm-corrected; after epochs 2 and 3 its gain is 22% and 18%. TurboVLA has no per-recording scores. Place error: 17 validation and 23 test episodes of the SmolVLA split, mean of two seeds; most of the gain comes from a few fish-scene episodes where the wrist-only policy misses by 100 mm or more.")

# ---------------------------------------------------------------- 10 experiment 6: other recording set
def _crg(f):
    d = json.load(open(f"{CR}/{f}"))
    j = d["team_metric_100ms"]["joints_mean_rad"]
    return 1 - j["policy"] / j["median_hold"], d["skill_vs_median_hold"]["50"]


_own = {"common": "team_common", "paired-wrist": "team_paired-wrist", "paired-both": "team_paired-both", "all-objects": "team_all-objects"}
_tgt_of = {"common": "A", "paired-wrist": "B", "paired-both": "B", "all-objects": "C"}
_tr = [("common", "A: old fish scenes, wrist"), ("paired-wrist", "B: fish scenes, wrist"), ("paired-both", "B: fish scenes, both cameras"), ("all-objects", "C: three objects, both cameras")]
_tests = {"A": "common", "B": None, "C": "all-objects"}


def _cc(src, col):
    if _tgt_of[src] == col:
        a, b = _crg(f"{_own[src]}/compare_test_best.json")
        return f'<td class="n" style="background:#F2F4F7"><b>{pct(a)}</b> · {pct(b)}</td>'
    tgt = {"A": "common", "C": "all-objects", "B": "paired-both" if src == "all-objects" else "paired-wrist"}[col]
    f = f"cross/{src}__{tgt}.json"
    if not os.path.exists(f"{CR}/{f}"):
        return '<td class="n" style="color:#8A93A0">–</td>'
    a, b = _crg(f)
    return f'<td class="n"><b>{pct(a)}</b> · {pct(b)}</td>'


_rows = "".join(f'<tr><td>{name}</td>' + "".join(_cc(src, c) for c in "ABC") + "</tr>" for src, name in _tr)
S("exp_sets", 1, f"""
<h2>Training on one recording set, testing on another</h2>
<div class="col" style="gap:20px">
{P("SmolVLA only. Each model is scored on the test recordings of every other set. Sets: A old fish scenes, B fish scenes with two plates, C three-object scenes.", style="font-size:28px")}
<table class="t" style="font-size:29px">
<tr><th>trained on ↓ / tested on →</th><th class="n">A</th><th class="n">B</th><th class="n">C</th></tr>
{_rows}
</table>
{P("Each cell: gain over the constant at 100 ms · at 1.7 s. Grey cells: tested on its own set. –: not tested (A has no usable external camera).", "cap")}
{P("On a new set the 100 ms gain drops to −33% to −64%, lower than for a new object within one set. At 1.7 s the gain falls from +41% to +48% to between −5% and +20%.", style="font-size:28px")}
</div>""", "Constant: median motion of the tested set's training recordings. Every 30 Hz frame of the 9 or 10 test recordings, one seed, checkpoint picked on the training set's own validation. OpenVLA and TurboVLA were not tested this way.")

# ---------------------------------------------------------------- OpenVLA in simulation
S("exp_sim", 1, f"""
<h2>OpenVLA in simulation, by dataset</h2>
<div class="col" style="gap:20px">
{P("MuJoCo copy of the arm and table. Success: the object's centre ends inside the plate (85 mm radius). 50 scenes per dataset, each with its own fine-tuned OpenVLA.", style="font-size:28px")}
<table class="t" style="font-size:28px">
<tr><th>dataset</th><th class="n">offline 100 ms error, mrad<br>(median baseline)</th><th class="n">success, OpenVLA's<br>own action output</th><th class="n">success, trajectory read<br>from OpenVLA features</th><th class="n">distance to plate<br>centre, mm</th></tr>
<tr><td>1: old fish scenes, wrist camera</td><td class="n">12.1 (12.5)</td><td class="n">0 / 50</td><td class="n"><b>39 / 50</b></td><td class="n">53</td></tr>
<tr><td>2: fish scenes, both cameras</td><td class="n">17.5 (17.8)</td><td class="n">0 / 50</td><td class="n"><b>45 / 50</b></td><td class="n">45</td></tr>
<tr><td>3: three objects, both cameras</td><td class="n">15.0 (16.1)</td><td class="n">0 / 50</td><td class="n"><b>48 / 50</b></td><td class="n">32</td></tr>
<tr><td><b>all</b></td><td class="n"></td><td class="n">0 / 150</td><td class="n"><b>132 / 150</b></td><td class="n">43</td></tr>
</table>
{P("Own action output: the model drives the arm step by step for 8 s. Trajectory read from features: a regression head on the frozen fine-tuned OpenVLA predicts the whole 88-step trajectory from the first image; simplified start positions. Distance: mean final distance of the object, regression rows.", "cap")}
{P("OpenVLA's own output never lifts the object. The same model's features are enough to place it in 88% of scenes.", style="font-size:28px")}
</div>""", "Offline errors are from OpenVLA's own evaluation of the adapters used in simulation (10, 10 and 9 test recordings). With the pretrained, not fine-tuned, OpenVLA features the regression reaches 36, 43 and 48 of 50; a method using only image colours and the command category reaches 136 of 150, a planner with known object positions 146. With the own action output the arm stays 357 to 382 mm from the plate centre. Further training in simulation lifted the own-output success to 5 of 150. SmolVLA and TurboVLA were not run in the simulator.")

# ---------------------------------------------------------------- 11 SmolVLA place error + video
S("smol_place", 2, f"""
<h2>SmolVLA: where the 1.7 s plan puts the object</h2>
<div class="split"><div class="figbox vbox"><img class="vid" src="{B(IMG['cam_still'])}" data-video="{B(IMG['cam_vid'])}" alt="Video: external camera view of a fish scene with a plain plate and a cross plate; the two-camera plan in blue ends near the plate the operator uses, the wrist-only plan in orange ends near the other plate" style="width:1200px;height:600px"></div>
<div class="side" style="font-size:27px;gap:18px">
{H("Place error")}
{P("Where the plan opens the gripper vs where the operator released the object, on the table, from frames 1.0 to 1.5 s before the release.")}
{H("Result")}
<table class="t" style="font-size:26px">
<tr><th>mm</th><th class="n">val</th><th class="n">test</th></tr>
<tr><td>hold still</td><td class="n">73</td><td class="n">66</td></tr>
<tr><td>wrist only</td><td class="n">50</td><td class="n">47</td></tr>
<tr><td>both cameras</td><td class="n"><b>32</b></td><td class="n"><b>27</b></td></tr>
</table>
{P("Video: orange wrist only, blue both cameras, white the operator, X the release point.", "cap")}
</div></div>""", "A small network fitted on the robot's pose logs turns joint angles into the gripper position; plans are drawn on the table with a fitted camera model (2 to 4 cm off), the numbers are computed in robot coordinates. SmolVLA split: 180 two-camera recordings, 126 training, 17 validation, 23 test; 14 recordings made after the external camera moved are kept out. Mean of two seeds. The camera helps most in the fish scenes, where after the grasp the wrist camera often does not show which plate has the cross. Episode scores in the video: wrist-only 100 and 125 mm, both cameras 16 and 51 mm.")

# ---------------------------------------------------------------- 12 SmolVLA inputs
S("smol_inputs", 2, f"""
<h2>SmolVLA: input ablation and image swap</h2>
<div class="two">
<div class="figbox"><img class="fig" src="{B(IMG['abl'])}" alt="Bar chart of place error when one input is removed at evaluation" style="max-height:470px">
{P("<b>Remove one input.</b> Black external image: 32 → 92 mm, worse than holding still (73 mm). Black wrist image: 59 mm. Empty command: no change.", style="font-size:26px")}</div>
<div class="figbox"><img class="fig" src="{B(IMG['swap'])}" alt="Bar chart of how far the place point moves when the external image comes from another episode" style="max-height:470px">
{P("<b>Swap the external image</b> for one from another episode. The place point moves 110 to 118 mm, towards the other episode's plate. Control (same episode, other moment): 19 to 42 mm.", style="font-size:26px")}</div>
</div>""", "Validation, 17 episodes, mean of two seeds. A black image is an input the policy never saw in training, so the bars show how much this policy relies on each input. Every object goes to the same plate, so placing needs no command. Swap donors: another episode of the same group whose place point is at least 80 mm away; the move covers about a third of the way. With the donor's first frame, where the arm is still far away, the point still moves 95 mm.")

# ---------------------------------------------------------------- 13 command following
S("command", 3, f"""
<h2>Command following</h2>
<div class="split"><div class="figbox vbox"><img class="vid" src="{B(IMG['cmd_still'])}" data-video="{B(IMG['cmd_vid'])}" alt="Video: external camera view of a three-object scene with the plans for the commands fish, pig and corn drawn on the table; the plans bunch together regardless of the command" style="width:1200px;height:600px"></div>
<div class="side" style="font-size:27px;gap:18px">
{H("Does the scene give the target away?")}
{P("Guessing the object from the scene alone, without any model: plate position 79%, object positions 77%; chance 33%.")}
{H("Does the word change the motion?")}
{P("Same frames, three words. Right word gives the motion closest to the operator: SmolVLA 0.50, OpenVLA 0.31; chance 0.33.")}
{P("SmolVLA's 1.7 s plans head to the named object at chance level: 0.32 to 0.36 on test.")}
{P("Video: SmolVLA, one plan per command, white the operator.", "cap")}
</div></div>""", "Each object was recorded in its own session, with the plate and objects in similar places, so the layout reveals the target. A clean test needs the same scene recorded with each command. Command test: 9 validation and 15 test scenes, frames from the first 0.3 s of motion, all three plans from the same start noise. Training on edited images that hide the layout did not change command accuracy (0.39 / 0.31 against 0.38 / 0.29 for the control).")

# ---------------------------------------------------------------- 14 word test
_w = "".join([_wr("OpenVLA", GR.get("openvla", {}).get("all-objects", {}).get("heldout")),
              _wr("SmolVLA", GR.get("smolvla", {}).get("all-objects", {}).get("heldout"))])
S("word", 3, f"""
<h2>Word test on the same frames</h2>
<div class="col" style="gap:22px">
{P("Both models trained on all three objects. 48 frames from the first second of held-out episodes, each run three times: with fish, pig and corn.", style="font-size:28px")}
<table class="t" style="font-size:28px">
<tr><th>model</th><th class="n">100 ms error, right / wrong word, mrad</th><th class="n">right word gives the closest motion<br>(chance 0.33)</th><th class="n">all three predictions equal</th><th class="n">frames / recordings</th></tr>
{_w}
</table>
{P("Intervals: 95%, bootstrap over recordings. Ties count as chance.", "cap")}
{P("For SmolVLA the right word makes the first 100 ms 4% closer to the operator; its 1.7 s plan still ends at the same object. For OpenVLA no effect of the right word was found.", style="font-size:28px")}
</div>""", "OpenVLA numbers recomputed from the teammates' saved predictions (selected checkpoint). SmolVLA: our training wording for each object, one start noise per frame shared by the three commands. OpenVLA's prediction changes with the word in 88% of frames, but not towards the operator.")

# ---------------------------------------------------------------- 15 summary
S("summary", 4, """
<h2>Summary and limitations</h2>
<div class="cols" style="gap:64px">
<div class="col" style="flex:1.2;gap:16px">
<h4>Results</h4>
<ul style="font-size:28px;line-height:1.4">
<li>Fine-tuning halves the error of TurboVLA and OpenVLA; without it both are worse than a constant.</li>
<li>At 100 ms all three models are within 13% of a constant; over 1.7 s SmolVLA beats it by 41%.</li>
<li>A new object or a new recording set lowers the gain of every model.</li>
<li>The external camera lowers the error of every model.</li>
<li>The scene layout reveals the target; the command word has little effect.</li>
<li>In simulation OpenVLA's own output fails (0 of 150); a trajectory read from its features succeeds in 132 of 150.</li>
</ul></div>
<div class="col" style="flex:1;gap:16px">
<h4>Limitations and next steps</h4>
<ul style="font-size:28px;line-height:1.4">
<li>Offline only: next, run the models on the robot and measure success.</li>
<li>Small test sets from the same recording days as training.</li>
<li>Record the same scene with each command to test command following.</li>
</ul></div>
</div>""", "The teammates' MuJoCo set-up gave 0% success for every OpenVLA variant, the base model included, in 80 control steps; it does not rank models yet. One seed for most splits; a second SmolVLA seed changed the gains by 1 to 2 points.")

ORDER = ["title", "task", "data", "models", "exp_common", "exp_finetune", "exp_horizon", "exp_object", "exp_camera", "exp_sets",
         "exp_sim", "smol_place", "smol_inputs", "command", "summary"]
SECTIONS = {"s1": {"description": "Task, datasets.", "start": "title"},
            "s2": {"description": "Three models on shared splits.", "start": "models"},
            "s3": {"description": "SmolVLA: plan and inputs.", "start": "smol_place"},
            "s4": {"description": "Command following.", "start": "command"},
            "s5": {"description": "Summary.", "start": "summary"}}

byid = {x[0]: x for x in slides}
slides = [byid[i] for i in ORDER]
NUM = {x[0]: i for i, x in enumerate(slides, 1)}
slides = [(sid, sec, _re.sub(r"@@([a-z_]+)@@", lambda m: str(NUM[m.group(1)]), body), aside, cls, style) for sid, sec, body, aside, cls, style in slides]
N = len(slides)
for f in os.listdir(f"{D}/slides"):
    if f.endswith(".html"):
        os.remove(f"{D}/slides/{f}")
for i, (sid, sec, body, aside, cls, style) in enumerate(slides, 1):
    body = _re.sub(r'(\d) (s|ms|mm|mrad|cm|px)\b', lambda m: m.group(1) + ' ' + m.group(2), body)
    html = (f'<section id="{sid}">\n{nav(sec)}\n{body.strip()}\n'
            f'<div class="foot"><span>{FOOT}</span><span>{i} / {N}</span></div>\n<aside>{aside}</aside>\n</section>\n')
    open(f"{D}/slides/{sid}.html", "w").write(html)
dj = json.load(open(f"{D}/deck.json"))
dj["order"] = ORDER
dj["cover"] = "title"
dj["title"] = "Imitation learning on a robot arm: three fine-tuned VLA models"
dj["sections"] = SECTIONS
json.dump(dj, open(f"{D}/deck.json", "w"), ensure_ascii=False)
print(N, "slides")
