"""Paired checkpoint, scene, and representation comparisons for the PiPER experiment."""
import gc
import json
from pathlib import Path
import sys

import numpy as np
import torch

import readout
import rollout
from planner import table_design

OUT = Path('diagnosis')
SIMPLE = OUT/'simple.json'
TEST = range(4000, 4050)


def simple_design():
    scenes=[]
    for dataset in range(3):
        for index in TEST:
            spec=table_design(dataset,index)
            spec['id']=f'adapt{dataset+1}_{index:04}'
            with np.load(Path('adapted')/(spec['id']+'.npz')) as recorded:
                assert spec==json.loads(recorded['spec'].item())
            scenes.append(spec)
    payload=json.dumps(scenes,indent=2)
    if SIMPLE.exists():
        assert SIMPLE.read_text()==payload
    else:
        SIMPLE.write_text(payload)


def run(part):
    OUT.mkdir(exist_ok=True)
    simple_design()
    if part in ('epoch','baseline') and (OUT/'external-conditions').is_file():
        print('REUSING_CONDITIONS',part,(OUT/'external-conditions').read_text().strip(),flush=True)
        return
    if part=='scenes':
        for ds in range(3):
            rollout.main(ds,OUT/'simple-selected',SIMPLE,88)
    elif part=='epoch':
        for condition in ('ep1','ep2','ep3'):
            for ds in (1,2,0):
                rollout.main(ds,f'trials-{condition}','design.json',80,condition)
    elif part=='baseline':
        for ds in (1,2,0):
            policy=rollout.Policy(ds,'base')
            readout.run(ds,condition='base',policy=policy,folder='adapted-base')
            del policy
            gc.collect()
            torch.cuda.empty_cache()
    else:
        raise ValueError(part)
    print('DIAGNOSIS_COMPLETE',part,flush=True)


if __name__=='__main__':
    run(sys.argv[1])
