"""Deck v3: section tracker, figure + explanation layout. Writes slides/*.html and deck.json."""
import json, os

D = "/Users/amir/skoltech_courses/planing/final_project/deck/project"
B = lambda h: f"/_blob/{h}"
IMG = dict(abl="38f0d023df9c8fa2336f8886ce7c6117", abl0="f53f6e0c53635518d9a54bc149a62f24", paired="c7713573f7d358bfc19215daf352f36c",
           groups="81b1f6c0eabd08ce47319dfb810b9fd0", swap="57d7fbb287768be4e7bcf3aebcb72617", leak="a5e44e6400eee8c3a52211903a34c90b",
           cacc="21b9a8f8622841d61637820ca8aa64f3", shift="4131e768dc19be5f6fb066217873ae48", cwhere="920eda3ecbb349ec6b552497fd7d41be", text="21ab37a81d2ba71282edd56941951f41",
           cam_still="4763e77f6ac7d99f4a9e4c53a5dbff90", cam_vid="0edbba704d3a21c63e4a5cc18360ba92", proto_still="ca0d23c6830a51f69cfcfd5e97d85aff",
           cmd_still="c6cc76d5ec95bf555e6b17cdd65a092d", cmd_vid="90add11589c4bf4d08e4670d185c0e1b",
           raw_still="b987f01b3d863bef0e6e7bd43971869a", raw_vid="0f4adf44c8f19827bdc15750551a5da5", paired2="0430a8ead6a0c1286792d7ec3c53b0af", groups2="7ebba5ebd7e9f06e2654701ea61ede40", text2="9e3d1d23ddb39331703fa90962bb8547", synth="753affd386a389a55abf5a14268e53d9", horizon="1a3bf348cb2fb69a9f864bdbd67eabe1")
SECS = ["1 Task and data", "2 Three models, one comparison", "3 SmolVLA: what it looks at", "4 Does it follow the command?", "5 Conclusions"]
FOOT = "Imitation learning on a robot arm · Planning Algorithms in AI · Skoltech 2026"
slides = []  # (id, sec index or None, body, aside)


def nav(sec):
    if sec is None:
        return ""
    spans = "".join(f'<span class="{"on" if i == sec else ""}">{s}</span>' for i, s in enumerate(SECS))
    return f'<div class="nav">{spans}</div>'


def S(sid, sec, body, aside, cls="", style=""):
    slides.append((sid, sec, body, aside, cls, style))


def blk(title, text):
    return f'<div class="blk"><h4>{title}</h4><p>{text}</p></div>'


def figslide(sid, sec, title, img, alt, side, take=None, cap=None, aside="", imgh=None):
    capx = f'<p class="figcap">{cap}</p>' if cap else ""
    tk = f'<div class="take">{take}</div>' if take else ""
    body = (f'<h2>{title}</h2><div class="split"><div class="figbox"><img class="fig" src="{B(IMG[img])}" alt="{alt}"{f' style="max-height:{imgh}px"' if imgh else ""}>{capx}</div>'
            f'<div class="side">{"".join(side)}</div></div>{tk}')
    S(sid, sec, body, aside)


# ================================================================ team comparison (inserted into gen_v3.py)
SCR = "/private/tmp/claude-501/s/855505978481/scratchpad"
TT = json.load(open(f"{SCR}/team_tables.json")) if os.path.exists(f"{SCR}/team_tables.json") else {"main": {}, "unseen_all": {}}
GR = json.load(open(f"{SCR}/team_grounding.json")) if os.path.exists(f"{SCR}/team_grounding.json") else {}
TXT = json.load(open(f"{SCR}/team_text.json")) if os.path.exists(f"{SCR}/team_text.json") else {}
MODELS = ["SmolVLA", "TurboVLA", "OpenVLA"]
PEND = '<span class="planned">running</span>'


def trow(key, model):
    for r in TT["main"].get(key, []):
        if r["model"] == model:
            return r
    return None


def cell(r, grey_base=True):
    if not r:
        return PEND
    sk = r["skill"] * 100
    col = "#2F6DB5" if sk > 0 else "#B5452F"
    return (f'{r["joints_mrad"]:.1f} <span style="color:{col};font-weight:700">({sk:+.0f}%)</span>')



SER = [("all-objects", "three objects", "all objects in training"),
       ("holdout-fish", "new object: fish", "trained on pig + corn"), ("holdout-pig", "new object: pig", "trained on fish + corn"),
       ("holdout-corn", "new object: corn", "trained on fish + pig"), ("paired-both", "fish scenes, two cameras", "two plates"),
       ("paired-wrist", "fish scenes, wrist only", "external view removed")]

# ---------------------------------------------------------------- 1 title
S("title", None, """
<p style="font-size:24px;color:#4F5A68;margin-bottom:22px">Planning Algorithms in AI · final project · Skoltech, December 2026</p>
<h1 style="max-width:1500px">Imitation learning on a robot arm</h1>
<p style="font-size:36px;line-height:1.3;margin-top:22px;max-width:1500px;color:#2F6DB5;font-weight:600">One pick-and-place dataset, three fine-tuned vision-language-action policies: SmolVLA, TurboVLA and OpenVLA</p>
<table class="t" style="margin-top:40px;max-width:1150px">
<tr><th>Team member</th><th>Contribution</th></tr>
<tr><td>[name]</td><td>[dataset role]; SmolVLA fine-tuning and evaluation</td></tr>
<tr><td>[name]</td><td>[dataset role]; TurboVLA fine-tuning, team comparison</td></tr>
<tr><td>[name]</td><td>[dataset role]; OpenVLA fine-tuning</td></tr>
</table>""", "All results are offline: a policy sees a recorded frame and predicts what the operator does next. Nothing was run on the robot in closed loop.",
  cls="title", style="justify-content:center;padding-top:80px")

# ---------------------------------------------------------------- 2 overview
S("overview", 0, """
<h2>Overview</h2>
<div class="cols" style="gap:56px">
<div class="col">
<div class="card"><h4>Goal</h4><p>A robot arm picks the object named in the command (fish, pig or corn) and puts it on the plate with the cross. The policy is a pretrained vision-language-action model fine-tuned on our own demonstrations.</p></div>
<div class="card"><h4>What we did</h4>
<ul style="font-size:25px"><li>Recorded 287 teleoperated demonstrations in three sets.</li>
<li>Fine-tuned three models of very different size: SmolVLA (0.45B), TurboVLA (0.2B), OpenVLA (7B).</li>
<li>Scored them offline on the same recordings, none of them used in training; then looked closer at SmolVLA.</li></ul></div>
</div>
<div class="col">
<h3 style="margin-bottom:4px">What we tested</h3>
<div class="item"><div class="num">1</div><p><b>Comparison.</b> On the same recordings, which model best predicts the operator's next motion?</p></div>
<div class="item"><div class="num">2</div><p><b>Horizon.</b> How does the error grow when a model plans further ahead?</p></div>
<div class="item"><div class="num">3</div><p><b>New object, new set.</b> Does a model handle an object, or a set of recordings, it never saw in training?</p></div>
<div class="item"><div class="num">4</div><p><b>Camera.</b> Does the external camera help SmolVLA put the object in the right place?</p></div>
<div class="item"><div class="num">5</div><p><b>Command.</b> Does any model use the object word in the command?</p></div>
</div>
</div>
<div style="margin-top:auto"><h4 style="margin-bottom:12px">Plan of the talk</h4>
<div class="cols" style="gap:16px;align-items:stretch">
<div class="card col" style="gap:4px;padding:14px 18px"><b style="font-size:24px">1 Task and data</b><span class="cap">slides @@il@@ to @@data@@</span></div>
<div class="card col" style="gap:4px;padding:14px 18px"><b style="font-size:24px">2 Three models, one comparison</b><span class="cap">slides @@models@@ to @@team_cross@@</span></div>
<div class="card col" style="gap:4px;padding:14px 18px"><b style="font-size:24px">3 SmolVLA: what it looks at</b><span class="cap">slides @@splits@@ to @@swap@@</span></div>
<div class="card col" style="gap:4px;padding:14px 18px"><b style="font-size:24px">4 Does it follow the command?</b><span class="cap">slides @@leak@@ to @@synth@@</span></div>
<div class="card col" style="gap:4px;padding:14px 18px"><b style="font-size:24px">5 Conclusions</b><span class="cap">slides @@cross@@ to @@summary@@</span></div>
</div></div>""", "Two metrics. Team comparison: error of the predicted joint motion over the next 100 ms against a constant baseline. SmolVLA deep dive: place error, the distance between where the 1.7 s plan would release the object and where the operator released it. Test recordings were scored once, at the end.")

# ---------------------------------------------------------------- 3 il
S("il", 0, """
<h2>Problem setup: behaviour cloning with action chunks</h2>
<div class="cols" style="gap:56px">
<div class="col" style="flex:1.25">
<p>A person teleoperates the arm; these demonstrations are the expert data. The policy is fitted to them by supervised learning.</p>
<table class="t">
<tr><td style="width:240px">state <i>s(t)</i></td><td>wrist image, external image, 6 joint angles and the gripper opening</td></tr>
<tr><td>goal</td><td>the command, for example "put the corn on the plate"</td></tr>
<tr><td>action</td><td>a chunk of future joint and gripper targets: SmolVLA 50 steps (1.7 s), TurboVLA 12 steps of 100 ms, OpenVLA one 100 ms step</td></tr>
<tr><td>policy <i>π</i></td><td>a pretrained vision-language-action model, fine-tuned on our data</td></tr>
<tr><td>loss</td><td>SmolVLA: flow matching (denoising); TurboVLA: L1 on the chunk; OpenVLA: cross-entropy on action tokens</td></tr>
</table>
</div>
<div class="col card" style="flex:1">
<h4>Consequences for evaluation</h4>
<p style="font-size:25px">Without the robot in the loop, a policy can only be scored open loop: from each recorded state, compare its predicted chunk with what the expert did next.</p>
<p style="font-size:25px">Open-loop scores miss distribution shift. In closed loop, small errors take the arm to states the expert never visited, and the errors compound. Action chunks make the policy decide less often but do not remove this.</p>
</div>
</div>
<div class="cols" style="gap:24px;margin-top:18px;align-items:stretch">
<div class="card col" style="gap:4px"><h4>Training data (SmolVLA)</h4><p style="font-size:24px">126 training episodes at 30 Hz give about 28 thousand frames; each frame is one pair (state, next 50 actions).</p></div>
<div class="card col" style="gap:4px"><h4>Training length (SmolVLA)</h4><p style="font-size:24px">8000 steps with batch 40, about 11 epochs over these 28 thousand frames.</p></div>
<div class="card col" style="gap:4px"><h4>Correlated frames</h4><p style="font-size:24px">Neighbouring frames have almost the same targets, so the effective number of independent samples is closer to 126 episodes than to 28 thousand frames.</p></div>
</div>
""",
  "Behaviour cloning minimises the distance between the policy's action and the expert's action over the demonstrations and treats the samples as i.i.d., which consecutive frames are not. DAgger would fix the shift by asking the expert to label states the policy visits; that needs the robot and was not done. The 50-step chunk at 30 Hz is SmolVLA's default.")

# ---------------------------------------------------------------- 4 data video
S("data", 0, f"""
<h2>Dataset: teleoperated demonstrations recorded by two cameras</h2>
<img class="vid" src="{B(IMG['raw_still'])}" data-video="{B(IMG['raw_vid'])}" alt="Video of one demonstration from the dataset: wrist camera on the left, external camera on the right; the arm picks up the pig and puts it on the plate" style="width:1720px;height:444px;transform:translate(0, 4px)">
<p class="cap" style="margin-top:10px">One validation demonstration in real time: wrist camera on the left, external camera on the right. The operator picks up the pig and puts it on the plate.</p>
<div class="cols" style="margin-top:24px;gap:36px;align-items:stretch">
<div class="card col"><h4>Hardware</h4><p style="font-size:24px">6-joint arm with a parallel gripper, 30 Hz. Wrist camera RealSense D405, external camera D435, both stored at 448 × 252 px. A demonstration takes 6 to 10 s.</p></div>
<div class="card col"><h4>Three sets of recordings</h4><p style="font-size:22px"><b>Old fish scenes</b> (99): wrist camera only. <b>Fish scenes</b> (99): the fish, a plain plate and a plate with a black cross; the fish always goes onto the cross plate; plates and fish move between blocks of ~10 recordings. <b>Three-object scenes</b> (89): fish, pig and corn and one plate that stays put; the command names the object to take.</p></div>
<div class="card col"><h4>Commands</h4><p style="font-size:22px">4 wordings per object, X = fish, pig or corn:<br>1. "pick up the X and put it on the plate"<br>2. "put the X on the plate"<br>3. "move the X onto the plate"<br>4. "place the X on a plate"</p></div>
</div>""", "The clip is validation episode 153 in real time. In the old fish scenes the external camera pointed at the ceiling, so only the wrist view is used there. The SmolVLA deep dive uses the two-camera sets (188 recordings, 180 kept); the team comparison uses all three sets.")

# ---------------------------------------------------------------- 5 splits
S("splits", 2, f"""
<h2>From 188 recordings to the training, validation and test splits</h2>
<div class="cols" style="gap:52px">
<div class="col" style="flex:1.35">
<table class="t" style="font-size:23px">
<tr><th>Group</th><th class="n">recorded</th><th class="n">dropped</th><th class="n">camera moved</th><th class="n">train</th><th class="n">val</th><th class="n">test</th></tr>
<tr><td>fish scenes</td><td class="n">99</td><td class="n">4</td><td class="n">14</td><td class="n">65</td><td class="n">8</td><td class="n">8</td></tr>
<tr><td>three objects, fish taken</td><td class="n">29</td><td class="n">0</td><td class="n">0</td><td class="n">21</td><td class="n">3</td><td class="n">5</td></tr>
<tr><td>three objects, pig taken</td><td class="n">29</td><td class="n">0</td><td class="n">0</td><td class="n">21</td><td class="n">3</td><td class="n">5</td></tr>
<tr><td>three objects, corn taken</td><td class="n">31</td><td class="n">4</td><td class="n">0</td><td class="n">19</td><td class="n">3</td><td class="n">5</td></tr>
<tr class="tot"><td>total</td><td class="n">188</td><td class="n">8</td><td class="n">14</td><td class="n">126</td><td class="n">17</td><td class="n">23</td></tr>
</table>
<p class="cap">Validation and test come from the same recording sessions as training, and in fish scenes from the same blocks.</p>
<img class="fig" src="{B(IMG['shift'])}" alt="Two external camera frames: the last episode used for training and the first camera-moved episode; the table and the robot sit in different places in the image" style="width:100%;border:1px solid #DDE1E6;border-radius:6px">
</div>
<div class="col side">
<div class="blk"><h4>Dropped: 8</h4><p>7 recordings have no grasp and release in the gripper log: the gripper stays open, stays closed, or never opens again. In 1 the external camera was misplaced.</p></div>
<div class="blk"><h4>Camera moved: 14</h4><p>The last 14 fish-scene recordings were made after the external camera moved. The pictures show the shift: left, the last training episode; right, the first after the move; the dashed lines mark the same pixels. These 14 are kept apart as a test of camera shift and never used for training.</p></div>
<div class="blk"><h4>Sessions and splits</h4><p>Each three-object group was recorded in a session of its own, so layouts inside a group look alike (see slide @@leak@@). Episodes were assigned to the splits at random within each group.</p></div>
</div>
</div>
""",
  "Quality checks in scripts/qc_v2.py. Grasp = the first gripper closing after at least 0.5 s open; release = the next opening. Dropped: fish2cam 153656 (gripper never closes), 153735 (never opens), 155417 (closes, never opens again), 153601 (external camera elsewhere); corn 162631, 163120, 163233, 170133 (no grasp or release). Camera-moved recordings: 161332 to 161804.")

# ---------------------------------------------------------------- 6 models
S("models", 1, """
<h2>Three pretrained VLA models, one per team member</h2>
<table class="t" style="font-size:21px">
<tr><th style="width:250px"></th><th>SmolVLA</th><th>TurboVLA</th><th>OpenVLA</th></tr>
<tr><td>size, start point</td><td>0.45B, lerobot/smolvla_base</td><td>0.2B, its LIBERO checkpoint</td><td>7B, openvla/openvla-7b</td></tr>
<tr><td>inputs</td><td>wrist + external image, joint angles, command</td><td>wrist + external image (256 px), joint angles, command</td><td>one 224 px image: wrist above, external below (two 224 × 112 halves); command; <b>no joint angles</b></td></tr>
<tr><td>output</td><td><b>plan of 50 steps, 1.7 s</b>: joint and gripper targets</td><td><b>plan of 12 steps</b>: joint change per 100 ms, gripper</td><td><b>one step</b>: joint change over the next 100 ms, gripper</td></tr>
<tr><td>fine-tuning</td><td>LoRA rank 16 on the language model; action expert in full; flow matching</td><td>all weights</td><td>LoRA rank 16; actions as tokens</td></tr>
<tr><td>schedule</td><td>batch 40, about 9 epochs (deep dive: 11), one L40</td><td>batch 32, 3 to 7 epochs, one A100</td><td>batch 16, 1 to 3 epochs, one A100</td></tr>
<tr><td>inference</td><td>0.2 to 0.27 s per 1.7 s plan, 2 GB (our shared L40)</td><td>31 ms, 0.9 GB on an RTX 4090 (paper)</td><td>about 6 actions/s, 15 GB on an RTX 4090 (paper)</td></tr>
</table>
<h4 style="margin-top:16px;margin-bottom:8px">How SmolVLA turns inputs into a plan</h4>
<div class="flow">
<div class="box">wrist image<br>external image<br>command text</div><span class="arr">→</span>
<div class="box wide"><b>vision-language model</b> SmolVLM2, 16 layers<br>frozen; LoRA adds small rank-16 matrices to attention</div><span class="arr">→</span>
<div class="box wide"><b>action expert</b>, trained in full<br>turns random start noise into a plan in 10 steps (flow matching); also sees the joint angles</div><span class="arr">→</span>
<div class="box">plan: 50 steps<br>× (6 joints + gripper)</div>
</div>
""",
  "SmolVLA is trained on offsets from the current joint angles and scored on absolute targets. Its inference time was measured at batch 1 on an L40 that another job was using at the same time, so it is an upper bound. TurboVLA and OpenVLA inference numbers come from their papers (RTX 4090), not from our hardware; the team did not measure them. TurboVLA starts from its LIBERO checkpoint; OpenVLA keeps the language model frozen and trains LoRA adapters. SmolVLA: light image augmentation (brightness, contrast, ±4 px shift).")

# ---------------------------------------------------------------- 7 protocol
S("protocol", 2, f"""
<h2>How a plan is scored: where would the policy put the object?</h2>
<div class="split">
<div class="figbox"><img class="fig" src="{B(IMG['proto_still'])}" alt="External camera view of a fish scene with two plans drawn on the table and the operator's release point marked" style="transform:translate(0, 2px)">
<p class="figcap">One frame of a fish-scene validation episode, inside the scoring window. Ring: each plan's place point. Large number: error of the plan made at this frame. Episode score: mean error of the plans made in the scoring window.</p>
<div class="tl">
<div class="tl-axis"></div>
<div class="tl-win" style="left:400px;width:108px"></div><p class="tl-lab" style="left:354px;top:-34px;width:200px;text-align:center">scoring window</p>
<div class="tl-tick" style="left:145px"></div><p class="tl-lab" style="left:96px;top:26px;width:100px;text-align:center">grasp</p>
<div class="tl-tick" style="left:723px"></div><p class="tl-lab" style="left:674px;top:-34px;width:100px;text-align:center">release</p>
<div class="tl-plan" style="left:400px;width:356px"></div><x-shape kind="arrow-right" style="position:absolute;left:752px;top:38px;width:28px;height:16px;background:#2F6DB5"></x-shape>
<p class="tl-lab" style="left:430px;top:54px;width:300px;text-align:center;color:#2F6DB5">a plan covers 1.7 s</p>
<p class="tl-lab" style="left:0;top:26px;width:60px">0 s</p>
</div></div>
<div class="side">
{blk("1. Plan", "From one recorded frame (two images, joint angles, command) the policy predicts the next 50 actions, 1.7 s: one plan. A small network fitted on the robot's pose logs turns joint angles into the gripper position. Pictures and videos draw this path on the table, under the gripper, through a camera model fitted on hand-marked gripper positions (typically 2 to 4 cm off). The scores are computed in robot coordinates, not from the picture.")}
{blk("2. Place error, the main metric", "Scoring window: the frames 1.0 to 1.5 s before the operator opens the gripper: the object is already held, and a 1.7 s plan includes the release. The plan's place point is where it opens the gripper. Place error is the distance on the table from this point to where the operator released the object, averaged over these frames.")}
{blk("3. Baseline", "Hold still: the error of a policy that does nothing, 73 mm on validation and 66 mm on test. A policy with a larger error has learned nothing useful about placing.")}
{blk("4. Statistics", "Each condition is the per-episode mean of two training seeds. Sign test: count the episodes where one policy is better; with no real difference this behaves like coin flips. Intervals: bootstrap over episodes; too narrow, since episodes of one session are alike.")}
</div></div>
""",
  "The kinematics network was fitted on stage-0 sessions. Object positions on the table come from colour blobs in the external image and a table homography (median error 5.5 cm). The camera model for the drawings: a pinhole camera per camera position (it moved between the fish and the three-object sessions), fitted on 10 and 20 frames where the gripper was marked by hand; mean error 5 to 8 px in the 448 × 252 frame, 6 to 19 px on an episode left out of the fit. A second start-noise draw moves the plan end by 9 to 12 mm on average. Episodes cluster by session, so the bootstrap intervals are optimistic.")

# ---------------------------------------------------------------- 9 paired
figslide("paired", 2, "The external camera lowers the mean place error: 50 → 32 mm (val), 47 → 27 mm (test)", "paired2",
         "Two panels, validation and test: one row per episode with two dots, orange for the wrist-only policy and blue for the two-camera policy, joined by a grey line; rows sorted by the wrist-only error, fish scenes in bold",
         [blk("Question", "Does training with the external camera make the place point more accurate?"),
          blk("Setup", "Two policies trained the same way: one sees only the wrist camera, the other both cameras. One row per held-out episode; each dot is the mean of two training seeds."),
          blk("Legend", "A long grey line is a big difference. Fish scenes in bold."),
          '<table class="t" style="font-size:22px"><tr><th></th><th class="n">val</th><th class="n">test</th></tr>'
          '<tr><td>episodes better with both cameras</td><td class="n">13 of 17</td><td class="n">16 of 23</td></tr>'
          '<tr><td>sign test p</td><td class="n">0.049</td><td class="n">0.093</td></tr>'
          '<tr><td>mean gain, mm [95% interval]</td><td class="n">17.8 [6.5, 31.0]</td><td class="n">20.7 [2.4, 43.4]</td></tr>'
          '<tr><td>median gain</td><td class="n">4.0 mm</td><td class="n">3.2 mm</td></tr></table>'],
         take="Both cameras are better in 29 of 40 episodes. Most of the mean gain comes from a few fish-scene episodes where the wrist-only policy misses by 100 mm or more.",
         aside="Sign test: count the episodes where one policy is better; with no real difference this behaves like coin flips. Wilcoxon p = 0.013 (val) and 0.13 (test). Seed to seed the place error changes by 1.3 mm (two-camera) and 3.7 mm (wrist-only). The heading after the grasp improves by 7.2 and 9.2 deg, sign test p = 0.63 and 0.41.")

# ---------------------------------------------------------------- 10 groups
figslide("groups", 2, "The camera helps when the fish is taken, in validation and in test alike", "groups2",
         "Horizontal bars per scene group, validation and test together: fish scenes 71 mm wrist-only against 28 mm with both cameras, 13 of 16 better; three objects with the fish taken 48 against 33 mm, 7 of 8; pig 37 against 38 mm, 5 of 8; corn 17 against 18 mm, 4 of 8",
         [blk("Question", "In which scenes does the external camera help?"),
          blk("Setup", "The 40 episodes of the previous slide, grouped by scene. The chart pools validation and test; the table shows each split on its own: wrist only → both cameras, in brackets the episodes better with both cameras."),
          '<table class="t" style="font-size:21px"><tr><th>mean place error, mm</th><th class="n">val</th><th class="n">test</th></tr>'
          '<tr><td>fish scenes</td><td class="n">53 → 28 (5 of 8)</td><td class="n">88 → 29 (8 of 8)</td></tr>'
          '<tr><td>3 objects, fish taken</td><td class="n">68 → 39 (3 of 3)</td><td class="n">36 → 29 (4 of 5)</td></tr>'
          '<tr><td>3 objects, pig taken</td><td class="n">59 → 55 (3 of 3)</td><td class="n">23 → 28 (2 of 5)</td></tr>'
          '<tr><td>3 objects, corn taken</td><td class="n">14 → 15 (2 of 3)</td><td class="n">18 → 20 (2 of 5)</td></tr></table>',
          blk("Result", "With the fish both splits gain; with the pig and the corn neither split gains clearly.")],
         take="Likely reason for the fish scenes: there are two plates, and after the grasp the wrist camera often does not see which one has the cross; the external camera does. Why the fish also gains in the three-object scenes, where the plate does not move, is not explained.",
         aside="Shuffling the group labels (fish scenes against the rest) gives p = 0.002; this grouping was chosen after seeing the results. In the corn and pig scenes the wrist-only error is already 17 to 37 mm. Camera-moved split (14 episodes): hold still 98 mm, wrist-only 235 mm, two-camera 173 mm; every policy fails there.")

# ---------------------------------------------------------------- 11 camera video
S("camvideo", 2, f"""
<h2>Two validation episodes: the two-camera plan goes where the operator puts the fish</h2>
<div class="split">
<div class="figbox vbox"><img class="vid" src="{B(IMG['cam_still'])}" data-video="{B(IMG['cam_vid'])}" alt="Video: external camera view of a fish scene with a plain plate and a cross plate; the two-camera plan in blue ends near the plate the operator uses, the wrist-only plan in orange ends near the other plate" style="width:1200px;height:600px;transform:translate(0, 1px)"></div>
<div class="side">
{blk("Videos", "Two fish-scene validation episodes in real time, external camera, seed 1. At every frame both policies plan the next 1.7 s from the same start noise.")}
{blk("Legend", "Colours, X and rings as on slide @@protocol@@. Cards: error of the current plan and the episode score.")}
{blk("Result", "Episode scores: wrist-only 100 and 125 mm, two-camera 16 and 51 mm. The blue badge marks the scoring window.")}
</div></div>
<div class="take">Plans are drawn on the table under the gripper. The white dot is the gripper point the plans are computed for; the dashed line drops it to the table, where the lines start. Drawing error typically 2 to 4 cm; the mm numbers are computed in robot coordinates.</div>""",
  "Paths: the gripper position from the learned kinematics, projected with a pinhole camera fitted per camera position on hand-marked gripper pixels (mean error 5 to 8 px of 448). Heights are set to the table level (the gripper height at the grasp). The X is the operator's release point; a ring marks where a plan opens the gripper, a dot where it ends.")

# ---------------------------------------------------------------- 8 ablation
figslide("abl", 2, "Input ablation: placing depends on both images, not on the command text", "abl",
         "Horizontal bars of validation place error for the two-camera and wrist-only policies with all inputs and with one input removed at test time",
         [blk("Question", "Which inputs does a trained policy use to decide where to put the object?"),
          blk("Setup", "At evaluation we remove one input of a trained policy: an image is replaced by a black one, or the command by an empty string. Validation, 17 episodes, mean of two seeds. The bars show how much a trained policy relies on each input. A policy trained without the external camera is the orange bar, 50 mm."),
          blk("Result", "Without the external image the two-camera policy goes from 32 to 92 mm, worse than holding still. Without the wrist image: 59 mm. With an empty command the error stays (32 and 50 mm): every object goes to the same plate, so placing needs no command.")],
         aside="A black image is an input the policy never saw in training, so the bars show how much a trained policy leans on each input, not what a policy trained without it would reach. The policy trained without the external camera is the wrist-only bar: 50 mm. The heading after the grasp of the two-camera policy goes from 12 to 30 deg without the external image.")

# ---------------------------------------------------------------- 12 swap
figslide("swap", 2, "Frame swap: another episode's image pulls the plan towards its plate", "swap",
         "Bars for validation and test, two seeds: the place point moves 110 to 118 mm when the external image comes from another episode, 98 to 113 mm of it towards that episode's place point, against 19 to 42 mm for a same-episode control image",
         [blk("Question", "Does the policy use the content of the external image, or just its presence?"),
          blk("Setup", "Keep the wrist image, joint angles and command; replace only the external image with one from another episode of the same group whose place point is at least 80 mm away. Control: an image from the same episode at another moment."),
          blk("Legend", "Light blue: how far the place point moves. Dark blue: the part of that move that points to the other episode's place point. Grey: the control. The other place point is on average 320 to 345 mm away."),
          blk("Result", "The place point moves 110 to 118 mm, almost all of it towards the other place point, about a third of the way. The wrist image and joint angles still come from the original episode. The control moves it 19 to 42 mm in no consistent direction.")],
         take="The policy uses what the external image shows, above all where the plate is.",
         aside="The swapped frame is taken 1.3 s before the donor's release, so it also shows the donor's arm near its plate. With the donor's first frame, where the arm is still far away, the place point moves 95 mm, 84% of it along the line to the donor's place point (validation, seed 1). 3 validation and 5 test episodes had no suitable donor.")

# ---------------------------------------------------------------- 13 leak
figslide("leak", 3, "The scene alone already reveals the target object", "leak",
         "Horizontal bars: share of three-object episodes where the target is guessed from one cue alone; plate position 0.79, object positions 0.77, robot start pose 0.56, simple rules 0.36 to 0.45, chance 0.33",
         [blk("Question", "Do the three-object scenes force the policy to read the command?"),
          blk("Setup", "For each episode we hide which object was taken, find the 5 other episodes most similar in one cue and take their majority vote: the plate position, the three object positions (colour blobs in the external image), or the robot's joint angles at the start. The policy is not involved."),
          blk("Legend", "Share of episodes guessed right. Dashed line: chance, 1 in 3. Dark: one cue each. Grey: simple rules, for example always the object farthest from the plate."),
          blk("Result", "The plate position alone names the right object in 79% of episodes, the object positions in 77%, the start pose in 56%. Each object was recorded in its own session, with the plate and the objects in similar places.")],
         take="So a policy can pick the right object without reading the command. A clean test needs the same scene recorded with each of the three commands; our data have no such scenes.",
         aside="Plate position and start pose: 85 three-object episodes; object positions: 77 of them (in 8 the colour detector missed an object). The plate position is taken as the operator's release point.")

# ---------------------------------------------------------------- 14 command test (both panels)
S("cmd", 3, f"""
<h2>The plans go to the named object about as often as chance</h2>
<div class="cols" style="gap:36px;margin-top:-12px;margin-bottom:16px">
<p style="font-size:22px;flex:1"><b>Setup:</b> three-object scenes (9 validation, 15 test), about 4 frames from the first 0.3 s of motion each. Per frame, three plans: "fish", "pig", "corn", same start noise. Later the arm's own position gives the target away.</p>
<p style="font-size:22px;flex:1"><b>Rule:</b> a plan heads to the object within 100 mm of its end, else to the one in its direction of motion. On the operator's own motion the rule is right in 89% (validation) and 94% (test) of cases.</p>
</div>
<div class="two">
<div class="figbox"><img class="fig" src="{B(IMG['cacc'])}" alt="Bars of balanced accuracy of the command test per run on validation and test, all near chance 0.33">
<p class="figcap"><b>Does the plan go to the named object?</b> Command accuracy: the share of plans heading to the named object, averaged over the three commands; dashed line: chance, 0.33; whiskers: 95% interval. <b>0.40 to 0.43 on validation, 0.32 to 0.36 on test.</b></p></div>
<div class="figbox"><img class="fig" src="{B(IMG['cwhere'])}" alt="Bars: on test 76 to 89% of plans head to the operator's object when the command names it and 75 to 83% when it names another object">
<p class="figcap"><b>Where do the test plans go instead?</b> Share of plans heading to the object the operator took. Dark: the command names that object; light: it names another one. <b>76 to 89% against 75 to 83%: the command barely matters.</b></p></div>
</div>
<div class="take" style="padding:10px 24px">On test every run is at chance level. Validation is slightly above, but 9 scenes are too few to rely on. The plan follows the scene, not the command.</div>""",
  "108 plans per run on validation (9 scenes), 189 on test (15 scenes). 'Heads to' = the object within 100 mm of the plan's end, otherwise the one in the direction of its movement; every plan is assigned to some object. Shift of the plan end towards the named object: 1.6 to 3.2 mm on validation, -4.8 to 0.8 mm on test; every interval includes 0. On validation the matching command raises the share heading to the operator's object from 0.19-0.28 to 0.39-0.53 in four runs, a weak, non-significant hint; 47 to 57% of validation plans head to the pig whatever the command.")

# ---------------------------------------------------------------- 16 command video
S("cmdvideo", 3, f"""
<h2>One scene, three commands: the plans do not go to the named object</h2>
<div class="split">
<div class="figbox vbox"><img class="vid" src="{B(IMG['cmd_still'])}" data-video="{B(IMG['cmd_vid'])}" alt="Video: external camera view of a three-object scene with the plans for the commands fish, pig and corn drawn on the table; the plans bunch together regardless of the command" style="width:1200px;height:600px"></div>
<div class="side">
{blk("Videos", "Two-camera policy, seed 1. Two validation episodes at half speed, from the start to just after the grasp: in the first the operator takes the pig, in the second the fish.")}
{blk("Legend", "Coloured lines: the plan for each command, all from the same start noise, drawn on the table under the gripper (white dot, dashed line down to the table). White line: what the operator did next. Cards: the object each plan heads to.")}
{blk("Result", "At 0.3 s in the first episode all three plans head to the corn, while the operator takes the pig. The three plans stay close together.")}
</div></div>
<div class="take">Not hand-picked: the first validation episode of the pig and of the fish group.</div>""",
  "Paths are drawn on the table plane with the fitted camera model (typically 2 to 4 cm off). Object rings sit at the detected colour blobs (the fish in the second episode was placed by hand: the detector missed it); the cards use these positions on the table, so they can differ slightly from the command test of slide @@cmd@@, which uses the table homography. All three plans share one start noise per frame, so the differences between them come from the command alone.")

# ---------------------------------------------------------------- 17 text
figslide("text", 3, "The command text changes the plan, but not towards the named object", "text2",
         "Bars: how far the plan end moves when only the start noise changes (11 mm; balanced run 9), when the object word changes (34; 39) and when the wording of the same command changes (47; balanced run 4)",
         [blk("Question", "The plan does not go to the named object. Does the text affect the plan at all?"),
          blk("Setup", "The frames of the command test (first 0.3 s of motion), one fixed start noise. We change one thing in the input and measure how far the end of the plan moves."),
          blk("Result", "A new object word moves the plan end 34 mm, three times more than a new start noise (11 mm). Rewording the same command moves it even more, 47 mm. The balanced run, trained with a new wording every time, ignores the wording (4 mm), and the object word still moves the plan 39 mm."),
          blk("Where to?", "For a given word about half of the move (39 to 61%) is the same in every scene, wherever the object lies. The move towards the named object is 2.8 mm [−1.2, 7.2]: no effect.")],
         take="The policy reacts to the words, but does not use them to find the object in the image.", imgh=560,
         aside="Standard runs: two wrist-only and two two-camera runs, each episode trained with one fixed wording. Rewording: 'pick up the X and put it on the plate' replaced by 'put the X on the plate'. With the held-out fourth wording the spreads are 35 to 49 mm. On training scenes the balanced run's word moves the plan 8.7 mm [3.4, 13.6] towards where the object usually lies.")

# ---------------------------------------------------------------- 18 synthetic re-layout
S("synth", 3, f"""
<h2>Training on edited images did not make the policy read the word</h2>
<div class="split">
<div class="figbox"><img class="fig" src="{B(IMG['synth'])}" alt="Four external camera frames of one scene: the recorded frame and three edited versions where the fish, pig, corn and the cross plate are cut out and pasted at new places; grey fill patches remain where objects were removed" style="max-height:560px">
<p class="figcap"><b>One recorded frame and three edited versions.</b> SAM 2 cuts out the objects and the cross plate; the holes are filled from the empty table; everything is pasted where it stood in other episodes. Each version gets its own command. Grey patches and rough edges remain.</p></div>
<div class="side">
{blk("Setup", "Train on images where the layout does not give the target away. 289 edited images from 15 three-object episodes (164 for training). The named object is pasted where the operator grasped; the guess of slide @@leak@@ falls to 0.33. 2500 more steps; an edited image replaces the real one in 60% of the frames that have edited versions. Control: the same steps on real images.")}
<table class="t" style="font-size:22px">
<tr><th>Measure</th><th class="n">edited</th><th class="n">control</th></tr>
<tr><td>command accuracy, real frames, val / test</td><td class="n">0.39 / 0.31</td><td class="n">0.38 / 0.29</td></tr>
<tr><td>command accuracy, held-out edited frames, val / test</td><td class="n">0.28 / 0.29</td><td class="n">0.27 / 0.30</td></tr>
<tr><td>place error, mm, val / test</td><td class="n">27.9 / 24.9</td><td class="n">28.2 / 25.1</td></tr>
</table>
{blk("Why", "On its own training frames the edited run is also at chance (0.34), and its plans for the three commands end closer together than in the control (23 against 49 mm); on held-out frames they do not (42 against 47 mm). Likely reason: the three versions of a frame share one arm pose and one recorded motion, so the policy can fit them without the word.")}
</div></div>
<div class="take">No measurable change (164 training images, one run). A fair test still needs real recordings of the same scene with each command.</div>""",
  "Command accuracy as on slide @@cmd@@ (chance 0.33); the wrist image is black before the grasp in training and test. 95% intervals on real frames: edited val 0.39 [0.35, 0.44], test 0.31 [0.27, 0.34]; control val 0.38 [0.27, 0.50], test 0.29 [0.25, 0.32]. On held-out edited frames 65 to 69% of the plans for a wrong command still go to the true target (control 67 to 88%; 89% on the edited run's training frames), so the arm still reveals it. The leak check covers only object and plate positions. A first version moved only the objects, not the plate; the plate still gave the target away and the policy learned that instead. Only 15 episodes gave usable cut-outs.")

# ---------------------------------------------------------------- 19 cross
def _count_pos(m):
    ks = [k + "/test" for k, _, _ in SER if not (m == "TurboVLA" and k.startswith("paired"))]
    rs = [trow(k, m) for k in ks]; rs = [r for r in rs if r]
    return f"{sum(r['skill'] > 0 for r in rs)} of {len(rs)}" if rs else PEND


def _gain_range(m):
    rs = [next((r for r in TT.get("unseen_all", {}).get(f"holdout-{o}", []) if r["model"] == m), None) for o in ("fish", "pig", "corn")]
    rs = [r for r in rs if r]
    return (f"{min(r['skill'] for r in rs) * 100:+.0f} to {max(r['skill'] for r in rs) * 100:+.0f}%" if rs else PEND)


def _word(m):
    d = GR.get(m.lower(), {}).get("all-objects", {}).get("heldout")
    return f"{d['right_word_closest_tie_aware']:.2f} [{d['closest_ci95'][0]:.2f}, {d['closest_ci95'][1]:.2f}]" if d else PEND


_ct = {m: trow("common/test", m) for m in MODELS}
NA = '<span style="color:#8C877E">not scored: no 1.7 s plan</span>'
S("cross", 4, f"""
<h2>Results at a glance</h2>
<table class="t" style="font-size:22px">
<tr><th style="width:560px">Measure</th><th class="n">reference</th><th class="n">SmolVLA</th><th class="n">TurboVLA</th><th class="n">OpenVLA</th></tr>
<tr><td>common split, test: joint error of the 100 ms motion, mrad (gain over the constant)</td><td class="n">constant</td>{"".join(f'<td class="n">{cell(_ct[m])}</td>' for m in MODELS)}</tr>
<tr><td>team series: test splits where the model beats the constant (comparable splits)</td><td class="n"></td>{"".join(f'<td class="n">{_count_pos(m)}</td>' for m in MODELS)}</tr>
<tr><td>new object, all its episodes: gain over the constant</td><td class="n">0%</td><td class="n">{_gain_range("SmolVLA")}</td><td class="n"><span style="color:#8C877E">3-recording test only: −1 to +6%</span></td><td class="n">{_gain_range("OpenVLA")}</td></tr>
<tr><td>right word gives the closest motion (same frames)</td><td class="n">chance 0.33</td><td class="n">{_word("SmolVLA")}</td><td class="n"><span style="color:#8C877E">not tested</span></td><td class="n">{_word("OpenVLA")}</td></tr>
<tr><td>external camera, with / without: place error, mm (val / test); 100 ms error, val + test</td><td class="n">hold still 73 / 66</td><td class="n">32 / 27 against 50 / 47<br><span class="cap">14.8 against 16.1 mrad, 17 of 19 better</span></td><td class="n">{NA}</td><td class="n">place: no 1.7 s plan<br><span class="cap">14.4 against 16.5 mrad, 14 of 20 better</span></td></tr>
<tr><td>command accuracy of the 1.7 s plan (val / test)</td><td class="n">chance 0.33</td><td class="n">0.40–0.43 / 0.32–0.36</td><td class="n">{NA}</td><td class="n">{NA}</td></tr>
<tr><td>frame swap: share of the way to the other episode's place point</td><td class="n">control: none</td><td class="n">31 to 33%</td><td class="n">{NA}</td><td class="n">{NA}</td></tr>
</table>
<div class="take">{TXT.get("cross_take", "At 100 ms all three models stay close to a constant. The word changes SmolVLA's first motion a little, but not where its plan ends; for OpenVLA no benefit of the right word was detected (48 frames). Only SmolVLA was scored on whole plans, where the external camera lowers the mean place error by about 40%, mostly by removing a few large misses.")}</div>""",
  "Rows 1 to 4: team protocol (slide @@team_protocol@@), each model's own validation-picked checkpoint, one seed. Rows 5 to 7: SmolVLA deep dive on its own split, mean of two seeds. TurboVLA's weights for the team series were deleted after scoring, so it has no new-object-on-all-episodes and no word-test numbers. OpenVLA predicts one 100 ms step and TurboVLA 1.2 s, so the 1.7 s plan measures apply to SmolVLA only. SmolVLA camera cell, second line: scripts/cam_pair_100ms.py, wrist-only against two-camera model on the 19 validation and test recordings of the two-plate fish scenes (broken recording left out), each recording weighted equally, exact Wilcoxon p = 0.0006, bootstrap interval of the mean difference [0.68, 1.75] mrad. OpenVLA camera cell: the teammates' camera20 test, adapter after epoch 1, 20 validation and test recordings weighted equally, Wilcoxon with Holm correction p = 0.011; after epochs 2 and 3 the gain is 22% and 18% (18 and 19 of 20 recordings).")

# ---------------------------------------------------------------- 19 limits
S("limits", 4, """
<h2>Limitations and next steps</h2>
<div class="cols" style="gap:48px;align-items:stretch">
<div class="card col"><h4>Limitations</h4>
<ul style="font-size:24px">
<li>Offline only: no runs on the real robot, no task success rate. The teammates' MuJoCo set-up gives 0% success for every OpenVLA variant, the untrained one included: in 80 control steps the arm never reaches the target. With an action head refitted on 40 simulated demonstrations success is 2 to 30%, and the base model does as well as the fine-tuned ones. The simulator does not yet measure our fine-tuning.</li>
<li>Same recordings for all models, but each keeps its own recipe, frame sampling and checkpoint rule; one seed for most splits.</li>
<li>Small test sets: 3 recordings per new object, 10 elsewhere; validation and test recordings come from the same recording days as training.</li>
<li>The scene layout reveals the target, so our data cannot test command following properly (slide @@leak@@); edited images did not help (slide @@synth@@).</li>
<li>Approximate geometry for the plan scores: learned kinematics, a fitted camera model.</li>
</ul></div>
<div class="card col"><h4>Next steps</h4>
<ul style="font-size:24px">
<li>Run the models on the robot from the same start layouts, at least 25 episodes each, and report success with intervals.</li>
<li>Record about 3 layouts with all three commands, 2 or 3 demonstrations each.</li>
<li>Score every model on whole plans and on the same frames; average over seeds.</li>
<li>Validation and test from new recording days.</li>
<li>Make the simulator usable for ranking: more control steps or starts closer to the target.</li>
</ul></div>
</div>""", "The place metric scores where the plan opens the gripper 1.0 to 1.5 s before the release; it does not score grasp quality or collisions. The group analysis and the pooled numbers are exploratory.")

# ---------------------------------------------------------------- 20 summary
S("summary", 4, f"""
<h2>Summary</h2>
<div class="col" style="gap:16px;max-width:1720px">
<div class="item"><div class="num">1</div><p class="big"><b>Data.</b> 287 teleoperated demonstrations in three sets, shared by three fine-tuned models: SmolVLA, TurboVLA and OpenVLA.</p></div>
<div class="item"><div class="num">2</div><p class="big"><b>Comparison.</b> {TXT.get("sum_compare", "On the same recordings the three models are close to a constant baseline at 100 ms.")}</p></div>
<div class="item"><div class="num">3</div><p class="big"><b>Horizon and camera.</b> Over a 1.7 s plan SmolVLA beats the constant by 41% (common split) and halves the hold-still error (deep dive); with the external camera its place error drops from 50 to 32 mm (validation) and 47 to 27 mm (test).</p></div>
<div class="item"><div class="num">4</div><p class="big"><b>New object.</b> {TXT.get("sum_new", "On an object never seen in training the gain over the constant shrinks or disappears.")}</p></div>
<div class="item"><div class="num">5</div><p class="big"><b>Command.</b> {TXT.get("sum_word", "Neither OpenVLA nor SmolVLA uses the object word; the scene layout already reveals the target.")}</p></div>
<div class="item"><div class="num">6</div><p class="big"><b>Limitations.</b> All results are offline; the next step is the robot in closed loop.</p></div>
</div>
<div class="cols" style="gap:24px;margin-top:40px;align-items:stretch">
<div class="card col" style="gap:2px"><span style="font-size:50px;font-weight:700;color:#2F6DB5">{TXT.get("card1", "±10%")}</span><span class="cap">{TXT.get("card1_cap", "gap to the constant at 100 ms, all models")}</span></div>
<div class="card col" style="gap:2px"><span style="font-size:50px;font-weight:700;color:#2F6DB5">50 → 32 mm</span><span class="cap">SmolVLA place error with the external camera (validation)</span></div>
<div class="card col" style="gap:2px"><span style="font-size:50px;font-weight:700;color:#2F6DB5">{TXT.get("card3", "≈ 0.33")}</span><span class="cap">{TXT.get("card3_cap", "right word gives the closest motion; chance is 0.33")}</span></div>
</div>""", "Numbers: comparison slides @@team_common@@ to @@team_cross@@; horizon slide @@horizon@@; camera slides @@paired@@ and @@groups@@; command slides @@cmd@@ to @@synth@@.")

# ---------------------------------------------------------------- team protocol
S("team_protocol", 1, f"""
<h2>One comparison for three models: same recordings, same metric</h2>
<div class="cols" style="gap:40px">
<div class="col" style="flex:1.15">
<table class="t" style="font-size:22px">
<tr><th>Recordings (one arm, 12 Dec)</th><th class="n">count</th><th>cameras</th><th>used for</th></tr>
<tr><td>old fish scenes</td><td class="n">99</td><td>wrist only</td><td>common split</td></tr>
<tr><td>fish scenes, two plates</td><td class="n">99</td><td>wrist + external</td><td>camera test; SmolVLA deep dive</td></tr>
<tr><td>three objects: fish, pig, corn</td><td class="n">29 + 29 + 31</td><td>wrist + external</td><td>new-object and command tests</td></tr>
</table>
<div class="card" style="margin-top:20px"><h4>The team metric</h4>
<p style="font-size:24px">From a recorded frame each model predicts how the six joints move in the next <b>100 ms</b>. Error: the mean absolute difference from what the operator did, in milliradians (mrad; 10 mrad ≈ 0.6°). The gripper is scored separately.</p></div>
</div>
<div class="col side">
{blk("Same recordings", "Every model is trained and tested on the same lists of recordings: about 80% train, 10% validation, 10% test, split by recording, never by frame. SmolVLA and TurboVLA keep the checkpoint their validation picks; OpenVLA uses a fixed 1-epoch checkpoint. Test recordings are scored once.")}
{blk("Baseline: the constant", "A fake policy that outputs the same motion for every frame: the median motion of the training set, gripper held. In tables, in parentheses: how much lower the model's error is than the constant's on the same frames; + better, − worse.")}
{blk("What differs", "Each model keeps its own training recipe and frame sampling (slide @@models@@). One training seed per model; a second SmolVLA seed gives −8% instead of −6% on the common test and +5% instead of +6% with two cameras.")}
</div></div>""",
  "Metric code: OpenVLA src/evaluate.py, TurboVLA report_claude/quality_metrics.py, SmolVLA scripts/eval_compare.py, written to the same definitions: change of the six joints over 100 ms in rad, gripper reading at +100 ms on a 0..1 scale (raw / 66640). Labels: the teammates take the nearest telemetry sample (at most 20 ms old); SmolVLA interpolates the log on a 30 Hz grid. On the frames of the teammates' word test the two labelings differ by 0.26 mrad on average (labels average 16.7 mrad). Baselines on each model's own frames; OpenVLA reports only the train median, so its column uses that one.")

# ---------------------------------------------------------------- common split
_c = {m: (trow("common/val", m), trow("common/test", m)) for m in MODELS}
_pick = {"SmolVLA": "by validation (whole 1.7 s plan)", "TurboVLA": "by validation", "OpenVLA": "after 1 epoch, fixed"}
_crow = "".join(f'<tr><td><b>{m}</b></td><td class="n">{cell(_c[m][0])}</td><td class="n">{cell(_c[m][1])}</td>'
                f'<td class="n">{(f"{_c[m][1]["grip"]:.3f}" if _c[m][1] and _c[m][1]["grip"] is not None else PEND)}</td>'
                f'<td style="color:#5A5A5A">{_pick[m]}</td></tr>' for m in MODELS)
S("team_common", 1, f"""
<h2>{TXT.get("common_title", "Common split: the three models on the same 10 + 10 sessions")}</h2>
<div class="cols" style="gap:40px">
<div class="col" style="flex:1.35">
<table class="t" style="font-size:23px">
<tr><th>Model</th><th class="n">validation, mrad<br>(vs baseline)</th><th class="n">test, mrad<br>(vs baseline)</th><th class="n">gripper error<br>test, 0 to 1</th><th>checkpoint picked</th></tr>
{_crow}
</table>
<p class="cap" style="margin-top:10px">Old fish scenes, wrist camera only: 79 training, 10 validation, 10 test recordings. Joint error of the 100 ms motion in mrad; in parentheses + means better than the constant, − worse. Fine-tuning matters: on these test frames OpenVLA without its adapter errs twice as much (teammates' check: 1.41° against 0.70°).</p>
</div>
<div class="col side">
{blk("Question", "Trained on the same demonstrations, which model predicts the operator's next motion best?")}
{blk("Result", TXT.get("common_result", "Filled in when the SmolVLA run finishes."))}
</div></div>
<div class="take">{TXT.get("common_take", "At 100 ms all three models are close to the constant baseline. The next slide shows why this horizon is hard to win and where the models differ.")}</div>""",
  "TurboVLA: step 1200, picked by its validation masked L1; the best test checkpoint (step 1000) would give 12.6 mrad. OpenVLA: the 1-epoch adapter fish-d405-1epoch. SmolVLA: run team_common, checkpoint picked by the validation error of the whole 1.7 s plan. Frames: TurboVLA and OpenVLA 939 / 841, SmolVLA every 30 Hz frame of the same recordings. The gripper error of OpenVLA is its raw reading error divided by 66640.")

# ---------------------------------------------------------------- horizon
HZ = json.load(open(f"{SCR}/v9fig/d_horizon.json")) if os.path.exists(f"{SCR}/v9fig/d_horizon.json") else None
_h = HZ or {"at_33ms": {}, "at_100ms": {}, "at_1p7s": {}}
_hg = lambda k, m: (f"{_h[k][m]:.2f}°" if m in _h[k] else "")
figslide("horizon", 1, "At 100 ms doing nothing is almost right; over 1.7 s SmolVLA halves the error", "horizon",
         "Line chart of SmolVLA's mean joint error against how far ahead in the plan, from 33 ms to 1.7 s, with hold-still and median baselines; the baselines grow to 12.7 degrees, the two-camera policy to 6.6 and the wrist-only policy to 7.1 degrees",
         [blk("Question", "Why are all models so close to the constant at 100 ms?"),
          blk("Setup", "SmolVLA plans 1.7 s ahead, so its error can be read at every step of the plan. Test split of the SmolVLA deep dive (slide @@splits@@), not the common split, mean of two seeds; baseline: hold still. 1° = 17.5 mrad."),
          blk("Result", f"In 100 ms the arm moves little, so doing nothing is almost right: {_hg('at_100ms','hold')} against {_hg('at_100ms','cam')} for the policy. At the first step (33 ms) the policy is even slightly worse ({_hg('at_33ms','cam')} against {_hg('at_33ms','hold')}). At 1.7 s the policy's error is half the baseline's: {_hg('at_1p7s','cam')} against {_hg('at_1p7s','hold')}. The external camera helps most late in the plan."),
          blk("Other models", "TurboVLA's own curve (team report, validation): for its longest-trained checkpoint the gain over the constant is largest at 100 ms and turns into a loss by 1.2 s. OpenVLA predicts one step only, so it has no curve.")],
         take="A single 100 ms number cannot rank these models well. For SmolVLA the deep dive therefore scores the whole plan: where it would put the object.",
         aside="Mean joint error over the six joints in degrees, test split of things_v2 (23 episodes), every second frame. Baselines: hold still = the current joint angles for every future step; median = current angles plus the median training motion over the same horizon, gripper held. 1 degree = 17.5 mrad.")

# ---------------------------------------------------------------- series
_star = lambda k, m: ('<sup>*</sup>' if m == "TurboVLA" and k.startswith("paired") else "")
_srow = "".join(f'<tr><td><b>{n}</b><br><span class="cap">{d}</span></td>' + "".join(f'<td class="n">{cell(trow(k + "/test", m))}{_star(k, m)}</td>' for m in MODELS) + "</tr>"
                for k, n, d in SER)
_un = TT.get("unseen_all", {})
_urow = "".join(f'<tr><td>{o}</td>' + "".join(f'<td class="n">{cell(next((r for r in _un.get("holdout-" + o, []) if r["model"] == m), None))}</td>' for m in ("SmolVLA", "OpenVLA")) + "</tr>"
                for o in ("fish", "pig", "corn"))
S("team_series", 1, f"""
<h2>{TXT.get("series_title", "Seven splits of the team series: test error, mrad (gain over the constant)")}</h2>
<div class="cols" style="gap:36px">
<div class="col" style="flex:1.5">
<table class="t" style="font-size:21px">
<tr><th>Split (test: 3 recordings per new object, 10 otherwise)</th><th class="n">SmolVLA</th><th class="n">TurboVLA</th><th class="n">OpenVLA</th></tr>
{_srow}
</table>
<div style="margin-top:22px">{blk("Caveat", "Test sets are small. <sup>*</sup>One two-plate test recording is broken (the gripper never closes) and long: two thirds of the frames. SmolVLA and OpenVLA are scored without it; TurboVLA saved no per-recording numbers, so its two rows include it.")}</div></div>
<div class="col side">
<h4 style="margin:0">New object, scored on all of its recordings</h4>
<table class="t" style="font-size:21px"><tr><th>held-out object</th><th class="n">SmolVLA</th><th class="n">OpenVLA</th></tr>{_urow}</table>
{blk("Result", TXT.get("series_result", "Filled in when the SmolVLA runs finish."))}
</div></div>""",
  "Sessions per split as in the teammates' study_20261214 (OpenVLA) and its TurboVLA mirror; SmolVLA trained on the same lists (3 to 4 sessions missing in two splits: dropped when our dataset was built). TurboVLA has the 3-session test only; its weights for these splits were deleted after scoring. Broken recording: paired/session_20261212_153656 (254 of 381 OpenVLA test frames); with it OpenVLA scores 29.0 mrad (−52%) with two cameras and 34.1 mrad (−79%) wrist-only, without it 15.4 (+13%) and 16.9 (+4%). Old fish scenes: same sessions as the common split. Gain = 1 − model error / error of the strongest constant on the same frames.")


# ---------------------------------------------------------------- cross check: trained on one set, tested on another
CR = f"{SCR}/cross_results"
def _cr(f):
    d = json.load(open(f"{CR}/{f}"))
    j = d["team_metric_100ms"]["joints_mean_rad"]
    return j["policy"] * 1000, 1 - j["policy"] / j["median_hold"], d["skill_vs_median_hold"]["50"]
def _pc(x):
    col = "#2F6DB5" if x > 0 else "#B5452F"
    return f'<span style="color:{col};font-weight:700">({x * 100:+.0f}%)</span>'.replace("-", "−")
def _sk(x):
    if round(x * 100) == 0:
        return '<span style="font-weight:700">0%</span>'
    col = "#2F6DB5" if x > 0 else "#B5452F"
    return f'<span style="color:{col};font-weight:700">{x * 100:+.0f}%</span>'.replace("-", "−")
OWN = {"common": "team_common", "paired-wrist": "team_paired-wrist", "paired-both": "team_paired-both", "all-objects": "team_all-objects"}
NAME = {"common": "old fish scenes, wrist", "paired-wrist": "fish scenes, wrist only", "paired-both": "fish scenes, two cameras", "all-objects": "three objects, two cameras"}
TGT = {"common": "old fish scenes", "paired-wrist": "fish scenes", "paired-both": "fish scenes", "all-objects": "three objects"}
PAIRS = [("common", "paired-wrist"), ("common", "all-objects"), ("paired-wrist", "common"), ("paired-wrist", "all-objects"), ("paired-both", "all-objects"), ("all-objects", "paired-both")]
_rows = ""
CROSS_ST = []
for s_, t_ in PAIRS:
    m, g, s50 = _cr(f"cross/{s_}__{t_}.json")
    om, og, os50 = _cr(f"{OWN[t_]}/compare_test_best.json")
    CROSS_ST.append((g, s50, og, os50))
    _rows += (f'<tr><td>{NAME[s_]}</td><td>{TGT[t_]}</td><td class="n">{m:.1f} {_pc(g)}</td><td class="n">{_sk(s50)}</td>'
              f'<td class="n" style="color:#5A5A5A">{om:.1f} {_pc(og)}, {_sk(os50)}</td></tr>')
_g = [x[0] for x in CROSS_ST]; _s = [x[1] for x in CROSS_ST]; _os = [x[3] for x in CROSS_ST]
def _r(a, b):
    return f"{a * 100:+.0f} to {b * 100:+.0f}%".replace("-", "−")
S("team_cross", 1, f"""
<h2>Trained on one set of recordings, tested on another: SmolVLA falls far below the constant</h2>
<div class="cols" style="gap:36px">
<div class="col" style="flex:1.6">
<table class="t" style="font-size:21px">
<tr><th>trained on</th><th>tested on</th><th class="n">100 ms, mrad<br>(vs constant)</th><th class="n">1.7 s plan<br>vs constant</th><th class="n">model trained on the tested set:<br>100 ms (vs constant), 1.7 s</th></tr>
{_rows}
</table>
<p class="cap" style="margin-top:10px">SmolVLA models of the team series, each scored on the test recordings of another set. Constant: from the training recordings of the tested set. Wrist-only models see only the wrist image.</p>
</div>
<div class="col side">
{blk("Question", "Does a policy trained on one set of recordings work on another set with the same arm?")}
{blk("Result", f"On another set the 100 ms error is {_r(min(_g), max(_g))} against the constant, worse than a new object inside the same set (slide @@team_series@@). Over the 1.7 s plan the gain drops to {_r(min(_s), max(_s))}, against {_r(min(_os), max(_os))} for a model trained on the tested set. The model trained on the old fish scenes keeps the most: {_sk(_s[0])} and {_sk(_s[1])} at 1.7 s.")}
</div></div>
<div class="take">A new scene set hurts more than a new object: each policy fits the set it was trained on.</div>""",
  "Run with scripts/cross_eval.sh; every 30 Hz frame of the 9 or 10 test recordings, one seed, checkpoint picked on the training set's own validation. Two-camera models are not tested on the old fish scenes: there the external camera points at the ceiling. The reference for three objects is the two-camera model, the only one trained there. OpenVLA and TurboVLA were not tested this way. 1.7 s gain = 1 − error at step 50 / error of the median-motion constant at step 50.")

# ---------------------------------------------------------------- word test on the same frames
def _wr(label, d, extra=""):
    if not d:
        return f'<tr><td>{label}</td><td class="n" colspan="4">{PEND}</td></tr>'
    ci = d["closest_ci95"]
    return (f'<tr><td>{label}{extra}</td><td class="n">{d["right_word_mrad"]:.1f} / {d["wrong_word_mrad"]:.1f}<br><span class="cap">gap {d["wrong_word_mrad"] - d["right_word_mrad"]:.2f} [{d["wrong_minus_right_mrad_ci95"][0]:.2f}, {d["wrong_minus_right_mrad_ci95"][1]:.2f}]</span></td>'
            f'<td class="n"><b>{d["right_word_closest_tie_aware"]:.2f}</b> [{ci[0]:.2f}, {ci[1]:.2f}]</td>'
            f'<td class="n">{d["identical_share"] * 100:.0f}%</td><td class="n">{d["frames"]} / {d["sessions"]}</td></tr>')
_w = "".join([_wr("OpenVLA, all objects", GR.get("openvla", {}).get("all-objects", {}).get("heldout")),
              _wr("SmolVLA, all objects", GR.get("smolvla", {}).get("all-objects", {}).get("heldout"))])
S("team_word", 3, f"""
<h2>{TXT.get("word_title", "Same frames, three commands: neither model uses the object word")}</h2>
<div class="cols" style="gap:36px">
<div class="col" style="flex:1.45">
<table class="t" style="font-size:22px">
<tr><th style="width:290px">Model (trained on all three objects)</th><th class="n">error, right / wrong word, mrad</th><th class="n">right word gives the closest motion<br>(chance 0.33) [95%]</th><th class="n">all three predictions equal</th><th class="n">frames / recordings</th></tr>
{_w}
</table>
<p class="cap" style="margin-top:10px">The teammates' word test: real frames from the first second of held-out three-object episodes; each frame is run three times, with "fish", "pig" and "corn". Ties count as chance. Interval: bootstrap over recordings.</p>
</div>
<div class="col side">
{blk("Question", "Does the word change the predicted motion at all, measured without our plan-scoring rule?")}
{blk("Result", TXT.get("word_result", "Filled in when the SmolVLA run finishes."))}
</div></div>
<div class="take">{TXT.get("word_take", "Two models, two different tests (100 ms motion here, 1.7 s plan on the previous slide), the same answer: the scene, not the word, decides where the arm goes.")}</div>""",
  "OpenVLA numbers recomputed from the teammates' saved predictions (prompts/grounding/all-objects.jsonl, selected checkpoint 282). SmolVLA: run team_all-objects on the same frames, our training wording for each object, one start noise per frame shared by the three commands. Held-out = validation and test episodes of the split. On training frames OpenVLA reaches 0.50 with the right word (memorised frames).")

# ---------------------------------------------------------------- write
ORDER = ["title", "overview", "il", "data", "models", "team_protocol", "team_common", "horizon", "team_series", "team_cross",
         "splits", "protocol", "paired", "groups", "camvideo", "abl", "swap",
         "leak", "cmd", "team_word", "cmdvideo", "text", "synth", "cross", "limits", "summary"]
byid = {x[0]: x for x in slides}
assert set(ORDER) == set(byid), (set(ORDER) ^ set(byid))
slides = [byid[i] for i in ORDER]
NUM = {x[0]: i for i, x in enumerate(slides, 1)}
import re as _re
def _refs(t):
    return _re.sub(r"@@([a-z_]+)@@", lambda m: str(NUM[m.group(1)]), t)
slides = [(sid, sec, _refs(body), _refs(aside), cls, style) for sid, sec, body, aside, cls, style in slides]
N = len(slides)
old = [f for f in os.listdir(f"{D}/slides") if f.endswith(".html")]
for f in old:
    os.remove(f"{D}/slides/{f}")
for i, (sid, sec, body, aside, cls, style) in enumerate(slides, 1):
    c = f' class="{cls}"' if cls else ""
    st = f' style="{style}"' if style else ""
    html = (f'<section id="{sid}"{c}{st}>\n{nav(sec)}\n{body.strip()}\n'
            f'<div class="foot"><span>{FOOT}</span><span>{i} / {N}</span></div>\n<aside>{aside}</aside>\n</section>\n')
    open(f"{D}/slides/{sid}.html", "w").write(html)
dj = json.load(open(f"{D}/deck.json"))
dj["order"] = [s[0] for s in slides]
dj["title"] = "Imitation learning on a robot arm: one dataset, three fine-tuned VLA policies"
dj["sections"] = {"s1": {"description": "Task and data: the project, behaviour cloning, the shared recordings.", "start": "title"},
                  "s2": {"description": "Three models, one comparison: model card, protocol, common split, horizon, team series.", "start": "models"},
                  "s3": {"description": "SmolVLA deep dive: its split, place error, external camera, input ablation, frame swap.", "start": "splits"},
                  "s4": {"description": "Does it follow the command: layout leak, command test, word test on shared frames, words, edited images.", "start": "leak"},
                  "s5": {"description": "Results at a glance, limits, summary.", "start": "cross"}}
dj["faces"] = {k: v for k, v in dj["faces"].items() if "sans" in k}
json.dump(dj, open(f"{D}/deck.json", "w"), ensure_ascii=False)
print(N, "slides")
