"""After the policy closes around the fish, test a vertical lift on the same state."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from env import PiperTabletop, build, mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from diagnosis_data import OUT, save_npz
from metrics import write

STEP_COUNT=10
CONTACT_FRAMES=10


def state_contact(scene,pose):
    scene.d.qpos[:]=pose
    mj.mj_kinematics(scene.m,scene.d)
    mj.mj_comPos(scene.m,scene.d)
    mj.mj_collision(scene.m,scene.d)
    return (scene.check_contact(scene.target,'link7') and
            scene.check_contact(scene.target,'link8'))


def trigger(model,spec,poses):
    query=PiperTabletop(model,spec)
    streak=0
    for index,pose in enumerate(poses[1:],1):
        streak=streak+1 if state_contact(query,pose) else 0
        if index%5==0 and streak>=CONTACT_FRAMES:
            return index//5
    return None


def replay_prefix(model,spec,actions,poses,stop):
    scene=PiperTabletop(model,spec)
    for action in actions[:stop]:
        mj.mj_forward(model,scene.d)
        scene.step(action)
    np.testing.assert_allclose(scene.trace,poses[:5*stop+1],atol=1.e-9,rtol=0.)
    return scene


def lift_targets(scene,lift_meters):
    model=scene.m
    query=mj.MjData(model)
    query.qpos[:]=scene.d.qpos
    mj.mj_kinematics(model,query)
    site=query.site('tips')
    origin=site.xpos.copy()
    rotation=site.xmat.reshape(3,3).copy()
    limits=model.jnt_range[:6].T
    q=np.clip(query.qpos[:6],*limits)
    result=[]
    for i in range(1,STEP_COUNT+1):
        a=i/STEP_COUNT
        desired=origin+np.array([0.,0.,lift_meters*a*a*(3.-2.*a)])
        def residual(angles):
            query.qpos[:6]=angles
            mj.mj_kinematics(model,query)
            delta=Rotation.from_matrix(rotation.T@site.xmat.reshape(3,3)).as_rotvec()
            return np.r_[site.xpos-desired,.12*delta]
        solution=least_squares(residual,q,bounds=limits,max_nfev=60)
        if np.linalg.norm(solution.fun)>.001:
            return None
        q=solution.x
        result.append(q.copy())
    return result


def height_metrics(scene,poses,origin):
    query=PiperTabletop(scene.m,scene.spec)
    z_index=query.m.jnt_qposadr[query.m.joint(query.target).id]+2
    z=np.asarray(poses)[:,z_index]-origin
    elevated=np.flatnonzero(z>.02)
    return dict(rise_mm=float(max(0.,z.max())*1000),
                lift_20mm=bool(len(elevated)),
                lift_20mm_held=any(state_contact(query,poses[i]) for i in elevated))


def run_branch(model,spec,actions,poses,stop,targets,low,width):
    scene=replay_prefix(model,spec,actions,poses,stop)
    opening=scene.d.ctrl[6]*2e6
    origin=float(scene.d.joint(scene.target).qpos[2])
    branch=[]
    for target in targets:
        requested=np.r_[target-scene.d.qpos[:6],opening]
        bins=((requested-low)/width*255).clip(0,254).astype(int)
        decoded=low+(bins+.5)/255*width
        mj.mj_forward(model,scene.d)
        scene.step(decoded)
        branch.append(decoded)
    states=np.asarray(scene.trace[stop*5:])
    return height_metrics(scene,states,origin),states,np.asarray(branch)


def case(job):
    path,rise_mm,destination=job
    with np.load(path) as arrays:
        spec=json.loads(arrays['spec'].item())
        actions=arrays['actions']
        poses=arrays['qpos'][:len(actions)*5+1]
    model=build(spec['dataset'])
    start=trigger(model,spec,poses)
    eligible=start is not None and start+STEP_COUNT<=len(actions)
    row=dict(scene=spec['id'],dataset=spec['dataset']+1,eligible=eligible,
             trigger_s=None if start is None else round(start*.1,2),ik_feasible=False)
    metrics=('rise_mm','lift_20mm','lift_20mm_held')
    row.update({f'{label}_{k}':None for label in ('recorded','hold','lift') for k in metrics})
    if not eligible:
        return row
    scene=replay_prefix(model,spec,actions,poses,start)
    targets=lift_targets(scene,rise_mm/1000.)
    row['ik_feasible']=targets is not None
    if targets is None:
        return row
    info=json.loads((OUT/'simple-sim-lora'/f'model{spec["dataset"]+1}.json').read_text())
    low=np.asarray(info['stats']['q01'])
    width=np.asarray(info['stats']['q99'])-low
    original=poses[5*start:5*(start+STEP_COUNT)+1]
    original_z=scene.d.joint(scene.target).qpos[2]
    observed=height_metrics(scene,original,original_z)
    still=np.repeat(scene.d.qpos[None,:6],STEP_COUNT,axis=0)
    held,held_states,held_commands=run_branch(model,spec,actions,poses,start,still,low,width)
    lifted,lifted_states,lifted_commands=run_branch(model,spec,actions,poses,start,targets,low,width)
    for label,metric in [('recorded',observed),('hold',held),('lift',lifted)]:
        row.update({f'{label}_{k}':v for k,v in metric.items()})
    save_npz(destination/path.name,spec=json.dumps(spec),branch_step=start,
             recorded_qpos=original,hold_qpos=held_states,lift_qpos=lifted_states,
             hold_actions=held_commands,lift_actions=lifted_commands)
    return row


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',type=int,default=2,choices=(1,2,3))
    parser.add_argument('--rise-mm',type=int,default=50,choices=(30,50))
    args=parser.parse_args()
    paths=sorted((OUT/'simple-sim-lora').glob(f'adapt{args.dataset}_*.npz'))
    assert len(paths)==50
    suffix='' if args.rise_mm==50 else f'-{args.rise_mm}mm'
    destination=OUT/('lift-control'+suffix)
    destination.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(case,[(p,args.rise_mm,destination) for p in paths]))
    write(OUT/f'lift-control-d{args.dataset}{suffix}.csv',rows)
    available=[r for r in rows if r['ik_feasible']]
    print('LIFT_CONTROL',args.dataset,'eligible',sum(r['eligible'] for r in rows),'feasible',len(available),flush=True)
    for condition in ('recorded','hold','lift'):
        for field in ('lift_20mm','lift_20mm_held'):
            print(condition,field,sum(r[f'{condition}_{field}'] for r in available),flush=True)


if __name__=='__main__':
    main()
