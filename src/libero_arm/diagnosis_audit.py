"""Replay each condition and compute paired inference-time comparisons."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from diagnosis_data import OUT, TEST, robot_state
from env import DESK, NAMES, PiperTabletop, build, mj
from metrics import summary, write

HEAD_DIGESTS={}
REQUIRED=[
    '../trials','../trials-ep1','../trials-ep2','../trials-ep3','../adapted','../adapted-base',
    'simple-selected','simple-sim-lora','original-sim-lora','pixels','oracle','oracle-quantized',
    *(f'chunk-h{h}-r{r}-state{s}' for h,r in ((1,1),(10,1),(10,10)) for s in (0,1)),
]

CONTRASTS=[
    ('1','epoch comparison on original scenes','../trials-ep1','../trials-ep2'),
    ('1','epoch comparison on original scenes','../trials-ep1','../trials-ep3'),
    ('1','validation-selected reference','../trials','../trials-ep2'),
    ('1','validation-selected reference','../trials','../trials-ep3'),
    ('2','same simplified scenes, token policy vs regression','simple-selected','../adapted'),
    ('3','retrain only original LoRA','simple-selected','simple-sim-lora'),
    ('3','retrain only original LoRA','../trials','original-sim-lora'),
    ('4','predict ten execute ten, no joint state','chunk-h1-r1-state0','chunk-h10-r10-state0'),
    ('4','predict ten execute ten, with joint state','chunk-h1-r1-state1','chunk-h10-r10-state1'),
    ('4','predict ten execute first, no joint state','chunk-h1-r1-state0','chunk-h10-r1-state0'),
    ('4','predict ten execute first, with joint state','chunk-h1-r1-state1','chunk-h10-r1-state1'),
    ('4','same ten-step head, no joint state','chunk-h10-r1-state0','chunk-h10-r10-state0'),
    ('4','same ten-step head, with joint state','chunk-h10-r1-state1','chunk-h10-r10-state1'),
    ('5','joint state for one step','chunk-h1-r1-state0','chunk-h1-r1-state1'),
    ('5','joint state for ten steps','chunk-h10-r10-state0','chunk-h10-r10-state1'),
    ('5','joint state, predict ten execute first','chunk-h10-r1-state0','chunk-h10-r1-state1'),
    ('6','same regression on untuned vs tuned backbone','../adapted-base','../adapted'),
    ('6','fixed regression, pixel features vs tuned backbone','pixels','../adapted'),
    ('control','same expert plan, action quantization','oracle','oracle-quantized'),
]


def read_design():
    original={s['id']:s for s in json.loads(Path('design.json').read_text())}
    simple={s['id']:s for s in json.loads((OUT/'simple.json').read_text())}
    assert len(original)==len(simple)==150
    return {**original,**simple}


def replay(folder,file,condition,design,models):
    with np.load(file) as archive:
        arrays=dict(archive)
    score=json.loads(arrays['score'].item())
    spec=json.loads(arrays['spec'].item())
    assert spec['id']==file.stem and spec==design[file.stem]
    actions=arrays['actions']
    ds=spec['dataset']
    stride=int(arrays.get('observation_every',1))
    observe=False
    if 'tokens' in arrays:
        tokens=arrays['tokens']
        info=json.loads((folder/f'model{ds+1}.json').read_text())
        stats=info['stats']
        centers=(np.arange(255)+.5)/255
        lookup=centers[(31999-tokens).clip(0,254)]
        decoded=np.asarray(stats['q01'])+(np.asarray(stats['q99'])-np.asarray(stats['q01']))*lookup
        np.testing.assert_allclose(actions,decoded,atol=1.e-9,rtol=0)
        assert arrays['sha256'].item()==info['sha256']
        assert len(actions)==(80 if file.stem.startswith('d') else 88)
        observe=True
    if 'head_sha256' in arrays:
        kind=condition.replace('chunk-','').split('-')
        stamp=f'd{ds+1}_{kind[0]}_{kind[2]}.pt'
        checkpoint=OUT/'heads'/stamp
        if checkpoint not in HEAD_DIGESTS:
            HEAD_DIGESTS[checkpoint]=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        assert HEAD_DIGESTS[checkpoint]==arrays['head_sha256'].item()
        assert len(arrays['observations'])==(88+stride-1)//stride
        observe=True
    if 'trajectory' in arrays:
        target=arrays['trajectory']
        np.testing.assert_allclose(actions[:,:6],target[:,:6]-arrays['qpos'][:len(actions)*5:5,:6],atol=1.e-9)
        np.testing.assert_allclose(actions[:,6],target[:,6]*1e6)
        assert len(actions)==88
    if condition in ('../adapted','../adapted-base'):
        index=int(file.stem.split('_')[-1])
        with np.load(folder/f'head{ds+1}.npz') as trained:
            row=np.flatnonzero(trained['held']==index).item()
            np.testing.assert_array_equal(arrays['trajectory'],trained['trajectories'][row])
            assert trained['sha256'].item()==arrays['sha256'].item()
    if 'requested_actions' in arrays:
        info=json.loads(Path(f'trials/model{ds+1}.json').read_text())
        low=np.asarray(info['stats']['q01'])
        width=np.asarray(info['stats']['q99'])-low
        bins=((arrays['requested_actions']-low)/width*255).clip(0,254).astype(int)
        np.testing.assert_allclose(actions,low+(bins+.5)/255*width)
        assert len(actions)==88 and arrays['sha256'].item()==info['sha256']
    if observe:
        assert len(arrays['observations'])==(len(actions)+stride-1)//stride
    model=models[ds]
    scene=PiperTabletop(model,spec)
    first_grasp=None
    first_lift=None
    for i,action in enumerate(actions):
        if observe and i%stride==0:
            mj.mj_forward(model,scene.d)
        if 'states' in arrays:
            np.testing.assert_allclose(robot_state(scene),arrays['states'][i],rtol=0.,atol=1.e-8)
        scene.step(action)
        if first_grasp is None and scene.grasped:
            first_grasp=round((i+1)*.1,2)
        if first_lift is None and scene.maxlift>.02:
            first_lift=round((i+1)*.1,2)
    replayed=scene.finish()
    np.testing.assert_allclose(scene.trace,arrays['qpos'],rtol=0,atol=1.e-9)
    for key,value in replayed.items():
        np.testing.assert_allclose(value,score[key],rtol=0,atol=1.e-7)
    assert score['success']==(score['distance_mm']<8.5 and score['stable'] and score['released'] and score['libero_on'])
    dx=score['x_mm']-1000*spec['goal'][0]
    dy=score['y_mm']-1000*spec['goal'][1]
    near_zero=np.max(np.abs(actions[:,:6]),axis=1)<.001
    object_start=arrays['qpos'][0,model.jnt_qposadr[model.joint(spec['object']).id]:][:3]
    tip_positions=[]
    for pose in arrays['qpos'][::5]:
        scene.d.qpos[:]=pose
        mj.mj_kinematics(model,scene.d)
        tip_positions.append(scene.d.site('tips').xpos.copy())
    tip_positions=np.asarray(tip_positions)
    tip_span=np.linalg.norm(tip_positions-tip_positions[0],axis=1).max()*1000
    minimum_pregrasp=np.linalg.norm(tip_positions-object_start,axis=1).min()*1000
    return dict(condition=condition,scene=spec['id'],dataset=ds+1,object=spec['object'],
                near_zero_pct=float(100*near_zero.mean()),first_near_zero=bool(near_zero[0]),
                dx_mm=dx,dy_mm=dy,observations=len(arrays.get('observations',[])),
                tip_span_mm=tip_span,closest_to_start_mm=minimum_pregrasp,
                first_grasp_s=first_grasp,first_lift_20mm_s=first_lift,**score)


def audit_group(name,ds,part,design):
    folder=OUT/name
    if name.startswith('../trials-ep'):
        from conditions import resolve
        epoch=name.removeprefix('../trials-')
        expected,checksum,_=resolve(epoch,NAMES[ds])
        info=json.loads((folder/f'model{ds+1}.json').read_text())
        assert Path(info['adapter']).resolve()==expected.resolve()
        assert info['sha256']==checksum
        assert info['condition']==epoch and info['steps']==80
    if name=='../adapted-base':
        with np.load(folder/f'head{ds+1}.npz') as base, np.load(Path('adapted')/f'head{ds+1}.npz') as tuned:
            for field in ('y','indices','held','hashes'):
                np.testing.assert_array_equal(base[field],tuned[field])
            assert base['sha256'].item()=='base' and tuned['sha256'].item()!='base'
    models={ds:build(ds)}
    group=[replay(folder,p,name,design,models) for p in part]
    return group


def collect(conditions,workers):
    design=read_design()
    jobs=[]
    for name in (conditions or REQUIRED):
        folder=OUT/name
        if not folder.is_dir():
            continue
        paths=[p for p in sorted(folder.glob('*.npz')) if p.stem in design]
        for ds in range(3):
            part=[p for p in paths if design[p.stem]['dataset']==ds]
            if len(part)!=50:
                print('PENDING',name,ds+1,len(part),flush=True)
                continue
            jobs.append((name,ds,part,design))
    allrows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=[pool.submit(audit_group,*job) for job in jobs]
        for (name,ds,_,_),result in zip(jobs,results):
            group=result.result()
            allrows.extend(group)
            print('REPLAYED',name,ds+1,sum(r['success'] for r in group),
                  np.mean([r['distance_mm'] for r in group]),flush=True)
    return allrows


def compare(rows):
    summaries=[]
    paired=[]
    lookup={}
    for name in sorted({r['condition'] for r in rows}):
        for dataset in (1,2,3):
            group=sorted((r for r in rows if r['condition']==name and r['dataset']==dataset),
                         key=lambda r:r['scene'])
            if not group:
                continue
            lookup[name,dataset]=group
            for obj in ['all',*sorted({r['object'] for r in group})]:
                subset=[r for r in group if obj=='all' or r['object']==obj]
                times=[r['first_lift_20mm_s'] for r in subset if r['first_lift_20mm_s'] is not None]
                summaries.append(dict(condition=name,dataset=dataset,object=obj,**summary(subset),
                                      under_8_5mm=sum(r['distance_mm']<8.5 for r in subset),
                                      near_zero_pct=np.mean([r['near_zero_pct'] for r in subset]),
                                      first_near_zero=sum(r['first_near_zero'] for r in subset),
                                      median_lift_time_s=float(np.median(times)) if times else None,
                                      median_tip_span_mm=np.median([r['tip_span_mm'] for r in subset]),
                                      median_closest_to_start_mm=np.median([r['closest_to_start_mm'] for r in subset])))
    rng=np.random.default_rng(42)
    for number,label,left,right in CONTRASTS:
        for ds in range(1,4):
            a=lookup.get((left,ds))
            b=lookup.get((right,ds))
            if a is None or b is None:
                continue
            assert [r['scene'] for r in a]==[r['scene'] for r in b]
            dd=np.array([q['distance_mm']-p['distance_mm'] for p,q in zip(a,b)])
            ss=np.array([int(q['success'])-int(p['success']) for p,q in zip(a,b)])*100
            ids=rng.integers(len(dd),size=(10000,len(dd)))
            ci=np.quantile(dd[ids].mean(1),[.025,.975])
            ih=np.quantile(ss[ids].mean(1),[.025,.975])
            paired.append(dict(experiment=number,contrast=label,dataset=ds,reference=left,variant=right,n=len(dd),
                               delta_mean_mm=dd.mean(),low_mm=ci[0],high_mm=ci[1],delta_success_pp=ss.mean(),
                               low_pp=ih[0],high_pp=ih[1]))
    return summaries,paired


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--complete',action='store_true')
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('conditions',nargs='*')
    args=parser.parse_args()
    rows=collect(args.conditions,args.workers)
    if args.complete:
        coverage={(r['condition'],r['dataset']) for r in rows}
        missing={(name,ds) for name in REQUIRED for ds in (1,2,3)}-coverage
        assert not missing,sorted(missing)
        assert len(rows)==len(REQUIRED)*150
    summaries,paired=compare(rows)
    for name,data in [('episodes',rows),('summary',summaries),('paired',paired)]:
        if data:
            temp=OUT/(name+'.tmp')
            write(temp,data)
            temp.replace(OUT/(name+'.csv'))
    if args.complete:
        print('DIAGNOSIS_FULLY_VERIFIED',len(rows),flush=True)
