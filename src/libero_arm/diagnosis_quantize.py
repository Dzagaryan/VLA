"""Check whether the existing simulator controller and action bins can execute expert plans."""
import json
from pathlib import Path

import numpy as np

from diagnosis_data import OUT, TEST, save_npz
from env import PiperTabletop, build
from planner import table_design


def run(ds):
    info=json.loads(Path(f'trials/model{ds+1}.json').read_text())
    low=np.asarray(info['stats']['q01'])
    width=np.asarray(info['stats']['q99'])-low
    folder=OUT/'oracle-quantized'
    folder.mkdir(exist_ok=True)
    model=build(ds)
    for index in TEST:
        spec=dict(table_design(ds,index),id=f'adapt{ds+1}_{index:04}')
        with np.load(OUT/'oracle'/(spec['id']+'.npz')) as recorded:
            targets=recorded['trajectory']
        scene=PiperTabletop(model,spec)
        requested=[]
        decoded=[]
        for t in targets:
            action=np.r_[t[:6]-scene.d.qpos[:6],t[6]*1e6]
            bins=((action-low)/width*255).clip(0,254).astype(int)
            quantized=low+(bins+.5)/255*width
            scene.step(quantized)
            requested.append(action)
            decoded.append(quantized)
        score=scene.finish()
        save_npz(folder/(spec['id']+'.npz'),spec=json.dumps(spec),qpos=scene.trace,
                 actions=decoded,requested_actions=requested,score=json.dumps(score),
                 sha256=info['sha256'])
    print('QUANTIZED_COMPLETE',ds+1,flush=True)


if __name__=='__main__':
    for dataset in range(3):
        run(dataset)
