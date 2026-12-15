"""Deck v3: section tracker, figure + explanation layout. Writes slides/*.html and deck.json."""
import json, os

D = "/Users/amir/skoltech_courses/planing/final_project/deck/project"
B = lambda h: f"/_blob/{h}"
IMG = dict(abl="38f0d023df9c8fa2336f8886ce7c6117", abl0="f53f6e0c53635518d9a54bc149a62f24", paired="c7713573f7d358bfc19215daf352f36c",
           groups="81b1f6c0eabd08ce47319dfb810b9fd0", swap="57d7fbb287768be4e7bcf3aebcb72617", leak="a5e44e6400eee8c3a52211903a34c90b",
           cacc="21b9a8f8622841d61637820ca8aa64f3", shift="4131e768dc19be5f6fb066217873ae48", cwhere="920eda3ecbb349ec6b552497fd7d41be", text="21ab37a81d2ba71282edd56941951f41",
           cam_still="4763e77f6ac7d99f4a9e4c53a5dbff90", cam_vid="0edbba704d3a21c63e4a5cc18360ba92", proto_still="ca0d23c6830a51f69cfcfd5e97d85aff",
           cmd_still="c6cc76d5ec95bf555e6b17cdd65a092d", cmd_vid="90add11589c4bf4d08e4670d185c0e1b",
           raw_still="b987f01b3d863bef0e6e7bd43971869a", raw_vid="0f4adf44c8f19827bdc15750551a5da5", paired2="0430a8ead6a0c1286792d7ec3c53b0af", groups2="7ebba5ebd7e9f06e2654701ea61ede40", text2="9e3d1d23ddb39331703fa90962bb8547", synth="753affd386a389a55abf5a14268e53d9")
SECS = ["1 Task and data", "2 Models and scoring", "3 What the policy looks at", "4 Does it follow the command?", "5 Conclusions"]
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


# ---------------------------------------------------------------- 1 title
S("title", None, """
<p style="font-size:24px;color:#4F5A68;margin-bottom:22px">Planning Algorithms in AI · final project · Skoltech, December 2026</p>
<h1 style="max-width:1500px">Imitation learning on a robot arm</h1>
<p style="font-size:36px;line-height:1.3;margin-top:22px;max-width:1450px;color:#2F6DB5;font-weight:600">A two-camera pick-and-place dataset and three fine-tuned vision-language-action policies</p>
<table class="t" style="margin-top:40px;max-width:1150px">
<tr><th>Team member</th><th>Contribution</th></tr>
<tr><td>[name]</td><td>[dataset role]; SmolVLA fine-tuning and evaluation</td></tr>
<tr><td>[name]</td><td>[dataset role]; model 2</td></tr>
<tr><td>[name]</td><td>[dataset role]; model 3</td></tr>
</table>""", "All results are offline: the policy sees a recorded frame and predicts the next 1.7 s of actions. Nothing was run on the robot in closed loop.",
  cls="title", style="justify-content:center;padding-top:80px")

# ---------------------------------------------------------------- 2 overview
S("overview", 0, """
<h2>Overview</h2>
<div class="cols" style="gap:56px">
<div class="col">
<div class="card"><h4>Goal</h4><p>A robot arm picks the object named in the command (fish, pig or corn) and puts it on the plate with the cross. The policy is a pretrained vision-language-action model fine-tuned on our own demonstrations.</p></div>
<div class="card"><h4>What we did</h4>
<ul style="font-size:25px"><li>Recorded 188 pick-and-place demonstrations with two cameras; 180 kept.</li>
<li>Fine-tuned SmolVLA with the wrist camera only and with both cameras, two seeds each; the teammates fine-tuned models 2 and 3.</li>
<li>Scored offline, on recorded frames: where would the policy put the object?</li></ul></div>
</div>
<div class="col">
<h3 style="margin-bottom:4px">What we tested</h3>
<div class="item"><div class="num">1</div><p><b>Placing.</b> Does the external camera help the policy put the object in the right place?</p></div>
<div class="item"><div class="num">2</div><p><b>Inputs.</b> How does the plan change when we remove or swap one input: an image or the command?</p></div>
<div class="item"><div class="num">3</div><p><b>Command.</b> In a scene with three objects, does the plan go to the object named in the command?</p></div>
<div class="item"><div class="num">4</div><p><b>Edited images.</b> Does training on images where the layout does not reveal the target help with the command?</p></div>
<div class="item"><div class="num">5</div><p><b>Camera shift.</b> How do the policies work after the external camera was moved?</p></div>
</div>
</div>
<div style="margin-top:auto"><h4 style="margin-bottom:12px">Plan of the talk</h4>
<div class="cols" style="gap:16px;align-items:stretch">
<div class="card col" style="gap:4px;padding:14px 18px"><b style="font-size:24px">1 Task and data</b><span class="cap">slides 3 to 5</span></div>
<div class="card col" style="gap:4px;padding:14px 18px"><b style="font-size:24px">2 Models and scoring</b><span class="cap">slides 6 and 7</span></div>
<div class="card col" style="gap:4px;padding:14px 18px"><b style="font-size:24px">3 What the policy looks at</b><span class="cap">slides 8 to 12</span></div>
<div class="card col" style="gap:4px;padding:14px 18px"><b style="font-size:24px">4 Does it follow the command?</b><span class="cap">slides 13 to 17</span></div>
<div class="card col" style="gap:4px;padding:14px 18px"><b style="font-size:24px">5 Conclusions</b><span class="cap">slides 18 to 20</span></div>
</div></div>""", "Place error, the main metric: distance between where the plan would release the object and where the operator released it. The test split was evaluated once, at the end.")

# ---------------------------------------------------------------- 3 il
S("il", 0, """
<h2>Problem setup: behaviour cloning with action chunks</h2>
<div class="cols" style="gap:56px">
<div class="col" style="flex:1.25">
<p>A person teleoperates the arm; these demonstrations are the expert data. The policy is fitted to them by supervised learning.</p>
<table class="t">
<tr><td style="width:240px">state <i>s(t)</i></td><td>wrist image, external image, 6 joint angles and the gripper opening</td></tr>
<tr><td>goal</td><td>the command, for example "put the corn on the plate"</td></tr>
<tr><td>action</td><td>a chunk <i>a(t) … a(t+49)</i>: joint and gripper targets for the next 1.7 s, as offsets from the current joint angles</td></tr>
<tr><td>policy <i>π</i></td><td>a pretrained vision-language-action model, fine-tuned on our data</td></tr>
<tr><td>loss</td><td>flow matching, a denoising objective from the diffusion-policy family</td></tr>
</table>
</div>
<div class="col card" style="flex:1">
<h4>Consequences for evaluation</h4>
<p style="font-size:25px">Without the robot in the loop, a policy can only be scored open loop: from each recorded state, compare its predicted chunk with what the expert did next.</p>
<p style="font-size:25px">Open-loop scores miss distribution shift. In closed loop, small errors take the arm to states the expert never visited, and the errors compound. Action chunks make the policy decide less often but do not remove this.</p>
</div>
</div>
<div class="cols" style="gap:24px;margin-top:18px;align-items:stretch">
<div class="card col" style="gap:4px"><h4>Training data</h4><p style="font-size:24px">126 training episodes at 30 Hz give about 28 thousand frames; each frame is one pair (state, next 50 actions).</p></div>
<div class="card col" style="gap:4px"><h4>Training length</h4><p style="font-size:24px">8000 steps with batch 40, which is about 11 epochs over these 28 thousand frames.</p></div>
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
<div class="card col"><h4>Two kinds of scene</h4><p style="font-size:24px"><b>Fish scenes</b> (99): the fish, a plain plate and a plate with a black cross; the fish always goes onto the cross plate. Plates and fish move between blocks of ~10 recordings. <b>Three-object scenes</b> (89): fish, pig and corn and one plate that stays put; the command names the object to take.</p></div>
<div class="card col"><h4>Commands</h4><p style="font-size:22px">4 wordings per object, X = fish, pig or corn:<br>1. "pick up the X and put it on the plate"<br>2. "put the X on the plate"<br>3. "move the X onto the plate"<br>4. "place the X on a plate"</p></div>
</div>""", "The clip is validation episode 153 in real time. An earlier fish-only, wrist-only dataset of 99 demonstrations was used for first tests and is not part of the 180.")

# ---------------------------------------------------------------- 5 splits
S("splits", 0, f"""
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
<div class="blk"><h4>Sessions and splits</h4><p>Each three-object group was recorded in a session of its own, so layouts inside a group look alike (see slide 13). Episodes were assigned to the splits at random within each group.</p></div>
</div>
</div>
""",
  "Quality checks in scripts/qc_v2.py. Grasp = the first gripper closing after at least 0.5 s open; release = the next opening. Dropped: fish2cam 153656 (gripper never closes), 153735 (never opens), 155417 (closes, never opens again), 153601 (external camera elsewhere); corn 162631, 163120, 163233, 170133 (no grasp or release). Camera-moved recordings: 161332 to 161804.")

# ---------------------------------------------------------------- 6 models
S("models", 1, """
<h2>Three pretrained VLA models, one per team member</h2>
<table class="t" style="font-size:22px">
<tr><th style="width:280px"></th><th>Model 1: SmolVLA</th><th>Model 2: [name]</th><th>Model 3: [name]</th></tr>
<tr><td>fine-tuned by</td><td>[name]</td><td class="planned">[name]</td><td class="planned">[name]</td></tr>
<tr><td>size, source</td><td>about 450M parameters, lerobot/smolvla_base</td><td class="planned">[size, source]</td><td class="planned">[size, source]</td></tr>
<tr><td>fine-tuning</td><td>LoRA rank 16 on the vision-language model; the action expert trained in full</td><td class="planned">[method]</td><td class="planned">[method]</td></tr>
<tr><td>actions</td><td>chunks of 50 steps (1.7 s): 6 joints and the gripper, given as offsets from the current joint angles</td><td class="planned">[chunk, action space]</td><td class="planned">[chunk, action space]</td></tr>
<tr><td>conditions</td><td>wrist camera only, and wrist + external camera; 2 training seeds each; one extra two-camera run, the <b>balanced run</b>: more weight on three-object frames near the grasp, a random wording for every sample</td><td class="planned">[conditions, seeds]</td><td class="planned">[conditions, seeds]</td></tr>
<tr><td>schedule</td><td>batch 40, 8000 steps, one GPU, 1.3 to 2.5 h per run</td><td class="planned">[schedule]</td><td class="planned">[schedule]</td></tr>
</table>
<h4 style="margin-top:18px;margin-bottom:8px">How SmolVLA turns inputs into a chunk</h4>
<div class="flow">
<div class="box">wrist image<br>external image<br>command text</div><span class="arr">→</span>
<div class="box wide"><b>vision-language model</b> SmolVLM2, 16 layers<br>frozen; LoRA adds small rank-16 matrices to attention</div><span class="arr">→</span>
<div class="box wide"><b>action expert</b>, trained in full<br>turns random start noise into a chunk in 10 steps (flow matching); also sees the joint state</div><span class="arr">→</span>
<div class="box">chunk: 50 steps<br>× (6 joints + gripper)</div>
</div>
""",
  "SmolVLA: the SmolVLM2 vision-language model cut to 16 layers, plus an action expert that turns random start noise into an action chunk by flow matching. LoRA targets the attention projections. Light image augmentation (brightness, contrast, ±4 px shift). Batch 64 and 48 ran out of memory with two cameras, so every compared run uses batch 40, scored at its last checkpoint. Balanced sampling: three-object frames near the grasp weighted 1 to 7, the three objects weighted equally, fish2cam x0.5, a new wording for every training item.")

# ---------------------------------------------------------------- 7 protocol
S("protocol", 1, f"""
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
{blk("Legend", "Colours, X and rings as on slide 7. Cards: error of the current plan and the episode score.")}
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
  "Paths are drawn on the table plane with the fitted camera model (typically 2 to 4 cm off). Object rings sit at the detected colour blobs (the fish in the second episode was placed by hand: the detector missed it); the cards use these positions on the table, so they can differ slightly from the command test of slide 14, which uses the table homography. All three plans share one start noise per frame, so the differences between them come from the command alone.")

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
{blk("Setup", "Train on images where the layout does not give the target away. 289 edited images from 15 three-object episodes (164 for training). The named object is pasted where the operator grasped; the guess of slide 13 falls to 0.33. 2500 more steps; an edited image replaces the real one in 60% of the frames that have edited versions. Control: the same steps on real images.")}
<table class="t" style="font-size:22px">
<tr><th>Measure</th><th class="n">edited</th><th class="n">control</th></tr>
<tr><td>command accuracy, real frames, val / test</td><td class="n">0.39 / 0.31</td><td class="n">0.38 / 0.29</td></tr>
<tr><td>command accuracy, held-out edited frames, val / test</td><td class="n">0.28 / 0.29</td><td class="n">0.27 / 0.30</td></tr>
<tr><td>place error, mm, val / test</td><td class="n">27.9 / 24.9</td><td class="n">28.2 / 25.1</td></tr>
</table>
{blk("Why", "On its own training frames the edited run is also at chance (0.34), and its plans for the three commands end closer together than in the control (23 against 49 mm); on held-out frames they do not (42 against 47 mm). Likely reason: the three versions of a frame share one arm pose and one recorded motion, so the policy can fit them without the word.")}
</div></div>
<div class="take">No measurable change (164 training images, one run). A fair test still needs real recordings of the same scene with each command.</div>""",
  "Command accuracy as on slide 14 (chance 0.33); the wrist image is black before the grasp in training and test. 95% intervals on real frames: edited val 0.39 [0.35, 0.44], test 0.31 [0.27, 0.34]; control val 0.38 [0.27, 0.50], test 0.29 [0.25, 0.32]. On held-out edited frames 65 to 69% of the plans for a wrong command still go to the true target (control 67 to 88%; 89% on the edited run's training frames), so the arm still reveals it. The leak check covers only object and plate positions. A first version moved only the objects, not the plate; the plate still gave the target away and the policy learned that instead. Only 15 episodes gave usable cut-outs.")

# ---------------------------------------------------------------- 19 cross
S("cross", 4, """
<h2>Results of the three models</h2>
<table class="t" style="font-size:23px">
<tr><th style="width:600px">Measure (validation unless noted)</th><th class="n">reference</th><th class="n">SmolVLA</th><th class="n">Model 2</th><th class="n">Model 3</th><th class="n">slide</th></tr>
<tr><td>place error, two cameras, mm (val / test)</td><td class="n">hold still 73.0 / 65.8</td><td class="n">32.2 / 26.7</td><td class="n planned">[ ]</td><td class="n planned">[ ]</td><td class="n">8</td></tr>
<tr><td>place error, wrist camera only, mm (val / test)</td><td class="n">hold still 73.0 / 65.8</td><td class="n">50.0 / 47.4</td><td class="n planned">[ ]</td><td class="n planned">[ ]</td><td class="n">8</td></tr>
<tr><td>episodes better with the external camera (val / test)</td><td class="n">half</td><td class="n">13 of 17 / 16 of 23</td><td class="n planned">[ ]</td><td class="n planned">[ ]</td><td class="n">8</td></tr>
<tr><td>two cameras, external image removed, mm</td><td class="n">hold still 73.0</td><td class="n">92.2</td><td class="n planned">[ ]</td><td class="n planned">[ ]</td><td class="n">11</td></tr>
<tr><td>two cameras, command text removed, mm</td><td class="n">all inputs 32.2</td><td class="n">31.8</td><td class="n planned">[ ]</td><td class="n planned">[ ]</td><td class="n">11</td></tr>
<tr><td>frame swap: share of the way to the other place point</td><td class="n">control: no direction</td><td class="n">31 to 33%</td><td class="n planned">[ ]</td><td class="n planned">[ ]</td><td class="n">12</td></tr>
<tr><td>command accuracy (val / test)</td><td class="n">chance 0.33</td><td class="n">0.40–0.43 / 0.32–0.33</td><td class="n planned">[ ]</td><td class="n planned">[ ]</td><td class="n">14</td></tr>
<tr><td>test plans to the operator's object when another is named</td><td class="n">when named: 0.79</td><td class="n">0.75 to 0.78</td><td class="n planned">[ ]</td><td class="n planned">[ ]</td><td class="n">14</td></tr>
<tr><td>camera-moved episodes (14), place error, mm</td><td class="n">hold still 98</td><td class="n">173 (wrist-only 235)</td><td class="n planned">[ ]</td><td class="n planned">[ ]</td><td class="n">5</td></tr>
</table>
<p class="note" style="margin-top:14px">SmolVLA: two-camera condition, mean or range over two seeds. Camera-moved: 14 fish episodes recorded after the external camera was shifted; every policy is worse than holding still there. Balanced run (slide 6): place error 27.5 / 26.0 mm, command accuracy still at chance.</p>
<div class="take">SmolVLA places the object within about 3 cm with both cameras and does not follow the object word. All models are evaluated with the same code.</div>""",
  "A model trained without the external camera has only the wrist-only row.")

# ---------------------------------------------------------------- 19 limits
S("limits", 4, """
<h2>Limitations and next steps</h2>
<div class="cols" style="gap:48px;align-items:stretch">
<div class="card col"><h4>Limitations</h4>
<ul style="font-size:26px">
<li>Offline plans only: no closed-loop runs, no task success rate.</li>
<li>Validation and test come from the training sessions. On the 14 camera-moved episodes every policy is worse than holding still (173 and 235 mm against 98 mm).</li>
<li>17 + 23 episodes for placing, 9 + 15 scenes for commands. Episodes cluster by session, so the intervals are too narrow.</li>
<li>Two training seeds and one start-noise draw per plan.</li>
<li>The layout reveals the target, so our data cannot test command following properly. Training on edited images did not change this (slide 17).</li>
<li>Approximate geometry: learned kinematics; object positions from an image-to-table mapping with a median error of 5.5 cm.</li>
</ul></div>
<div class="card col"><h4>Next steps</h4>
<ul style="font-size:26px">
<li>Record about 3 layouts with all three commands, 2 or 3 demonstrations each (18 to 27 episodes).</li>
<li>Move the plate in the three-object scenes too, to test whether the camera gain follows plate variation.</li>
<li>Run both policies on the robot from the same start layouts.</li>
<li>Validation and test from new sessions; a third seed; several noise draws.</li>
</ul></div>
</div>""", "The place metric scores where the plan opens the gripper 1.0 to 1.5 s before the release; it does not score grasp quality or collisions. The group analysis and the pooled numbers are exploratory.")

# ---------------------------------------------------------------- 20 summary
S("summary", 4, """
<h2>Summary</h2>
<div class="col" style="gap:18px;max-width:1700px">
<div class="item"><div class="num">1</div><p class="big"><b>Dataset.</b> 180 demonstrations with a wrist and an external camera: 126 for training, 17 validation, 23 test, 14 with a moved camera.</p></div>
<div class="item"><div class="num">2</div><p class="big"><b>Camera.</b> With the external camera SmolVLA's mean place error drops from 50 to 32 mm (validation) and from 47 to 27 mm (test). The gain comes mostly from the fish scenes, where the cross plate moves; the typical episode gains 3 to 4 mm, sign test on test: p&nbsp;=&nbsp;0.09.</p></div>
<div class="item"><div class="num">3</div><p class="big"><b>Inputs.</b> Placing depends on both images. An image from another episode moves the plan about 110 mm, almost all of it towards that episode's plate.</p></div>
<div class="item"><div class="num">4</div><p class="big"><b>Command.</b> No run goes to the named object clearly more often than chance. The plate and the layout reveal the target, so the data rarely require reading the word. Training on edited images did not change this.</p></div>
<div class="item"><div class="num">5</div><p class="big"><b>Limitations.</b> All results are offline plans on the recorded sessions; nothing was run on the robot in closed loop.</p></div>
</div>
<div class="cols" style="gap:24px;margin-top:48px;align-items:stretch">
<div class="card col" style="gap:2px"><span style="font-size:50px;font-weight:700;color:#2F6DB5">50 → 32 mm</span><span class="cap">mean place error with the external camera (validation)</span></div>
<div class="card col" style="gap:2px"><span style="font-size:50px;font-weight:700;color:#2F6DB5">110 to 118 mm</span><span class="cap">plan shift when the external image comes from another episode</span></div>
<div class="card col" style="gap:2px"><span style="font-size:50px;font-weight:700;color:#2F6DB5">0.32 to 0.43</span><span class="cap">command accuracy; chance is 0.33</span></div>
</div>""", "Numbers behind each point: (1) slide 5; (2) slides 8 and 9; (3) slides 11 and 12; (4) slides 13 to 17; (5) slides 18 and 19.")

# ---------------------------------------------------------------- write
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
dj["title"] = "Imitation learning on a robot arm: dataset and fine-tuned VLA policies"
dj["sections"] = {"s1": {"description": "Task and data: the project, behaviour cloning, the dataset and its splits.", "start": "title"},
                  "s2": {"description": "Models and scoring.", "start": "models"},
                  "s3": {"description": "What the policy looks at: the external camera, input ablation, frame swap.", "start": "paired"},
                  "s4": {"description": "Does it follow the command: layout leak, command test, words, edited images.", "start": "leak"},
                  "s5": {"description": "Results table for the three models, limits, summary.", "start": "cross"}}
dj["faces"] = {k: v for k, v in dj["faces"].items() if "sans" in k}
json.dump(dj, open(f"{D}/deck.json", "w"), ensure_ascii=False)
print(N, "slides")
