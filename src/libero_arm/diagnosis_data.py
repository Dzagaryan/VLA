"""Replay kinematics demonstrations and record supervised camera, action and joint-state samples."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from env import PiperTabletop, build, render_context
from planner import route, table_design

OUT=Path('diagnosis')
TRAIN=range(1000,1300)
VALID=range(1300,1330)
TEST=range(4000,4050)
STEPS=88


def save_npz(path, **arrays):
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        np.savez_compressed(stream,**arrays)
    temp.replace(path)


def teacher_targets(dataset, index, model, spec):
    if index in TRAIN:
        group=2 if dataset==2 else 0
        return np.load(f'teaching/s{group}_{index}.npy')
    return np.array([np.r_[q,width] for _,q,width,_ in route(model,spec)])


def generate(dataset):
    folder=OUT/'data'/f'd{dataset+1}'
    folder.mkdir(parents=True,exist_ok=True)
    model=build(dataset)
    oracle_dir=OUT/'oracle'
    oracle_dir.mkdir(exist_ok=True)
    with render_context(model,144,256) as renderer:
        for index in (*TRAIN,*VALID,*TEST):
            spec=table_design(dataset,index)
            spec['id']=f'adapt{dataset+1}_{index:04}'
            demo_path=folder/f'{index}.npz'
            oracle_path=oracle_dir/(spec['id']+'.npz')
            if index in TEST and oracle_path.is_file():
                continue
            if index not in TEST and demo_path.is_file():
                continue
            targets=teacher_targets(dataset,index,model,spec)
            assert targets.shape==(STEPS,7)
            scene=PiperTabletop(model,spec)
            frames,states,stamps,actions,observations=[],[],[],[],[]
            for step,target in enumerate(targets):
                if index not in TEST and step%5==index%5:
                    image=scene.observe(renderer)
                    frames.append(np.asarray(image))
                    stamps.append(step)
                    states.append(robot_state(scene))
                    observations.append(hashlib.sha256(image.tobytes()).hexdigest())
                action=np.r_[target[:6]-scene.d.qpos[:6],target[6]*1e6]
                actions.append(action)
                scene.step(action)
            score=scene.finish()
            if index in TEST:
                save_npz(oracle_path,spec=json.dumps(spec),qpos=scene.trace,
                         actions=actions,trajectory=targets,score=json.dumps(score),
                         sha256='kinematics')
            else:
                save_npz(demo_path,frames=frames,states=states,steps=stamps,
                         actions=np.asarray(actions)[stamps],observations=observations,
                         target=targets,spec=json.dumps(spec),score=json.dumps(score))
            if index%20==0:
                print('DEMONSTRATION',dataset+1,index,score['success'],flush=True)
    print('DATA_COMPLETE',dataset+1,flush=True)


def robot_state(scene):
    pos=scene.d.qpos
    vel=scene.d.qvel
    return np.r_[pos[:6],(pos[6]-pos[7])*20,vel[:6],(vel[6]-vel[7])*20]


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('dataset',type=int,choices=(1,2,3))
    generate(args.parse_args().dataset-1)
