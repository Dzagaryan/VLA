"""Compare batched, single-example and reference decoding on identical initial images."""
from collections import defaultdict
import json

import numpy as np
import torch

from diagnosis_data import OUT, TEST
from env import PiperTabletop, build, render_context
from metrics import write
from planner import table_design
from rollout import Policy


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    records=[]
    real=json.loads(open('design.json').read())
    for ds in range(3):
        model=build(ds)
        policy=Policy(ds)
        designs=dict(original=[s for s in real if s['dataset']==ds][:12],
                     simplified=[table_design(ds,i) for i in list(TEST)[:12]])
        with render_context(model,144,256) as renderer:
            grouping=defaultdict(list)
            for layout,specs in designs.items():
                for spec in specs:
                    grouping[layout,spec['instruction']].append(spec)
            for (layout,prompt),specs in grouping.items():
                images=[PiperTabletop(model,s).observe(renderer) for s in specs]
                batched,_=policy.predict(images,prompt)
                text=f'In: What action should the robot take to {prompt.strip().lower()}?\nOut:'
                for a,image,spec in zip(batched,images,specs):
                    one,_=policy.predict([image],prompt)
                    ref=policy.proc(text,image,return_tensors='pt')
                    standard=policy.model.predict_action(input_ids=ref.input_ids.cuda(),
                        pixel_values=ref.pixel_values.to('cuda',torch.bfloat16),unnorm_key='real_arm',do_sample=False)
                    row=dict(dataset=ds+1,layout=layout,scene=spec['id'],
                             batch_joint_max_rad=float(np.abs(a[:6]-one[0,:6]).max()),
                             first_joint_max_rad=float(np.abs(one[0,:6]-standard[:6]).max()),
                             batch_gripper_um=float(abs(a[6]-one[0,6])),
                             first_gripper_um=float(abs(one[0,6]-standard[6])),
                             batch_small=bool(np.all(np.abs(a[:6])<.001)),
                             single_small=bool(np.all(np.abs(one[0,:6])<.001)),
                             reference_small=bool(np.all(np.abs(standard[:6])<.001)))
                    records.append(row)
        del policy
        torch.cuda.empty_cache()
        print('PROBE_COMPLETE',ds+1,flush=True)
    write(OUT/'decoding.csv',records)


if __name__=='__main__':
    run()
