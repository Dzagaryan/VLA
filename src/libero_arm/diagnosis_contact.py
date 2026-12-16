"""Recompute the contact and lift phases from the recorded MuJoCo states."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from diagnosis_audit import read_design
from diagnosis_data import OUT
from env import PiperTabletop, build, mj
from metrics import write

DT=.02
LIFT_MM=20.
PHASES=[
    'simple-selected','simple-sim-lora','oracle-quantized','../adapted',
    'chunk-h1-r1-state0','chunk-h1-r1-state1',
    'chunk-h10-r10-state0','chunk-h10-r10-state1',
    'chunk-h10-r1-state0','chunk-h10-r1-state1',
]


def longest_true(mask):
    edges=np.diff(np.r_[False,mask,False].astype(np.int8))
    starts=np.flatnonzero(edges==1)
    ends=np.flatnonzero(edges==-1)
    return int(np.max(ends-starts)) if len(starts) else 0


def inspect(model,path,recorded):
    with np.load(path) as arrays:
        spec=json.loads(arrays['spec'].item())
        score=json.loads(arrays['score'].item())
        actions=arrays['actions']
        poses=arrays['qpos'][:len(actions)*5+1]
    assert spec==recorded
    scene=PiperTabletop(model,spec)
    object_body=scene.d.body(scene.target)
    tips=scene.d.site('tips')
    origin=object_body.xpos.copy()
    both=[]
    tip_z=[]
    object_z=[]
    distance_xy=[]
    plate=[]
    for pose in poses[1:]:
        scene.d.qpos[:]=pose
        # Positions and contacts here are determined by qpos. No actions are changed.
        mj.mj_kinematics(model,scene.d)
        mj.mj_comPos(model,scene.d)
        mj.mj_collision(model,scene.d)
        both.append(scene.check_contact(scene.target,'link7') and
                    scene.check_contact(scene.target,'link8'))
        tip_z.append(tips.xpos[2]*1000.)
        object_z.append((object_body.xpos[2]-origin[2])*1000.)
        distance_xy.append(float(np.linalg.norm(object_body.xpos[:2]-spec['goal'])*1000.))
        plate.append(scene.check_contact(scene.target,'goal'))
    both=np.asarray(both)
    dz=np.asarray(object_z)
    tip_z=np.asarray(tip_z)
    assert bool(both.any())==score['grasped'],path
    np.testing.assert_allclose(max(0.,float(dz.max())),score['lift_mm'],atol=1.e-7)
    lifted=dz>LIFT_MM
    first=np.flatnonzero(both)
    start=int(first[0]) if len(first) else None
    joined=np.flatnonzero(both & lifted)
    if len(joined):
        first_lift_index=int(joined[0])
        post_lift_dist=distance_xy[first_lift_index:]
        opened=np.flatnonzero(~both[first_lift_index:])
        post_lift=dict(closest_after_held_lift_mm=min(post_lift_dist),
                       ever_within_20mm_after_held_lift=min(post_lift_dist)<20.,
                       ever_within_8_5mm_after_held_lift=min(post_lift_dist)<8.5,
                       plate_after_held_lift=any(plate[first_lift_index:]),
                       distance_on_first_contact_loss_mm=post_lift_dist[int(opened[0])] if len(opened) else None)
    else:
        post_lift=dict(closest_after_held_lift_mm=None,ever_within_20mm_after_held_lift=False,
                       ever_within_8_5mm_after_held_lift=False,plate_after_held_lift=False,
                       distance_on_first_contact_loss_mm=None)
    timing={}
    if start is not None:
        window=slice(start,start+int(1./DT)+1)
        commanded=[]
        begin=(start+5)//5
        end=min(len(actions),(start+1+int(1./DT))//5)
        joint_bounds=model.jnt_range[:6].T
        for i in range(begin,end):
            scene.d.qpos[:]=poses[i*5]
            mj.mj_kinematics(model,scene.d)
            actual=tips.xpos[2]
            scene.d.qpos[:6]=np.clip(scene.d.qpos[:6]+actions[i,:6],*joint_bounds)
            mj.mj_kinematics(model,scene.d)
            commanded.append((tips.xpos[2]-actual)*1000.)
        timing=dict(first_contact_s=round((start+1)*DT,3),
                    first_window_s=round((len(tip_z[window])-1)*DT,3),
                    tip_rise_1s_mm=float(tip_z[window].max()-tip_z[start]),
                    object_rise_1s_mm=float(dz[window].max()-dz[start]),
                    contact_time_1s_s=round(both[window][1:].sum()*DT,3),
                    max_commanded_rise_1s_mm=max(commanded,default=None),
                    commands_up_2mm_1s=sum(value>2. for value in commanded))
    else:
        timing=dict.fromkeys(('first_contact_s','first_window_s','tip_rise_1s_mm',
                              'object_rise_1s_mm','contact_time_1s_s',
                              'max_commanded_rise_1s_mm','commands_up_2mm_1s'))
    return dict(scene=spec['id'],dataset=spec['dataset']+1,object=spec['object'],
                both_contact=bool(both.any()),longest_both_s=round(longest_true(both)*DT,3),
                contact_200ms=longest_true(both)>=10,object_above_20mm=bool(lifted.any()),
                lifted_with_both=bool(len(joined)),
                lift_time_s=round((np.flatnonzero(lifted)[0]+1)*DT,3) if lifted.any() else None,
                lift_with_both_time_s=round((joined[0]+1)*DT,3) if len(joined) else None,
                plate_contact=score['plate_contact'],hit=score['success'],**timing,**post_lift)


def group(dataset,name):
    folder=OUT/name
    design=read_design()
    paths=sorted(folder.glob(f'adapt{dataset}_*.npz'))
    if len(paths)!=50:
        return []
    model=build(dataset-1)
    return [dict(condition=name,**inspect(model,p,design[p.stem])) for p in paths]


def aggregate(rows):
    complete_window=[r for r in rows if r['first_window_s']==1.]
    return dict(condition=rows[0]['condition'],dataset=rows[0]['dataset'],n=len(rows),
                contact=sum(r['both_contact'] for r in rows),
                contact_200ms=sum(r['contact_200ms'] for r in rows),
                lifted=sum(r['object_above_20mm'] for r in rows),
                lifted_with_both=sum(r['lifted_with_both'] for r in rows),
                near_20mm_after_held_lift=sum(r['ever_within_20mm_after_held_lift'] for r in rows),
                near_8_5mm_after_held_lift=sum(r['ever_within_8_5mm_after_held_lift'] for r in rows),
                plate_after_held_lift=sum(r['plate_after_held_lift'] for r in rows),
                median_closest_after_lift_mm=median(rows,'closest_after_held_lift_mm'),
                median_distance_on_first_contact_loss_mm=median(rows,'distance_on_first_contact_loss_mm'),
                hit=sum(r['hit'] for r in rows),n_complete_windows=len(complete_window),
                median_contact_time_1s_s=median(complete_window,'contact_time_1s_s'),
                median_tip_rise_1s_mm=median(complete_window,'tip_rise_1s_mm'),
                median_object_rise_1s_mm=median(complete_window,'object_rise_1s_mm'),
                median_max_commanded_rise_1s_mm=median(complete_window,'max_commanded_rise_1s_mm'),
                median_commands_up_2mm_1s=median(complete_window,'commands_up_2mm_1s'),
                median_first_contact_s=median(rows,'first_contact_s'))


def median(rows,key):
    values=[row[key] for row in rows if row[key] is not None]
    return float(np.median(values)) if values else None


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--datasets',nargs='+',type=int,choices=(1,2,3),default=[1,2,3])
    parser.add_argument('--workers',type=int,default=5)
    options=parser.parse_args()
    pairs=[(ds,name) for ds in options.datasets for name in PHASES]
    episodes=[]
    summary=[]
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        futures=[pool.submit(group,ds,name) for ds,name in pairs]
        for (ds,name),future in zip(pairs,futures):
            rows=future.result()
            if rows:
                aggregate_row=aggregate(rows)
                summary.append(aggregate_row)
                episodes.extend(rows)
                print('CONTACT',json.dumps(aggregate_row),flush=True)
            else:
                print('PENDING',ds,name,flush=True)
    label='-'.join(map(str,options.datasets))
    write(OUT/f'contact-episodes-{label}.csv',episodes)
    write(OUT/f'contact-summary-{label}.csv',summary)


if __name__=='__main__':
    main()
