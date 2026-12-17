"""Summarize paired noun substitutions. Run beside exported JSONL and original study results."""
import csv
import json
from pathlib import Path
from collections import defaultdict
import numpy as np

HERE = Path(__file__).resolve().parent
OBJECTS = ('fish','pig','corn')


def write(name,rows):
    with (HERE/name).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def distance(x,y):
    err = np.abs(x-y)
    return np.stack((err[...,:6].mean(-1)*1000,err[...,6]),axis=-1)


def collect(model):
    rows = [json.loads(line) for line in (HERE/(model+'.jsonl')).read_text().splitlines()]
    seen = model=='all-objects'
    step = rows[0]['checkpoint']
    split = 'test_all' if seen else 'unseen_all'
    path = HERE.parent/('study-'+model)/f'eval_{split}_checkpoint-{step}_frames.csv'
    with path.open(encoding='utf-8') as stream:
        original = defaultdict(list)
        for r in csv.DictReader(stream):
            original[r['session']].append(r)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['session']].append(r)
    assert grouped.keys()==original.keys()
    assert len(grouped)=={'holdout-fish':29,'holdout-pig':29,'holdout-corn':31,'all-objects':9}[model]
    reference = []
    checks = []
    output = []
    for sid,block in grouped.items():
        src = original[sid]
        n = min(len(src),8)
        check = [src[int((i+.5)*len(src)/n)] for i in range(n)]
        assert [r['image'] for r in block]==[r['image'] for r in check]
        obj = block[0]['object']
        assert all(r['object']==obj and r['checkpoint']==step for r in block)
        assert seen or model=='holdout-'+obj
        truth = np.array([r['action'] for r in block])
        p = {key:np.array([r['pred'][key] for r in block]) for key in (*OBJECTS,'object')}
        assert all(x.shape==(n,7) and np.isfinite(x).all() for x in [truth,*p.values()])
        orig = np.array([[float(r[f'pred_J{j}_rad']) for j in range(1,7)] for r in check])
        reference.extend(abs(orig-p[obj][:,:6]).mean(1)*1000)
        checks.append(dict(model=model,session=sid,frames=n,
                           original_joint_difference_mrad=abs(orig-p[obj][:,:6]).mean()*1000,
                           same_joints_pct=100*np.all(np.isclose(orig,p[obj][:,:6],rtol=0,atol=1e-10),axis=1).mean()))
        np.testing.assert_allclose(abs(truth[:,:6]).sum(1),[float(r['joint_motion_rad']) for r in check])
        other = [k for k in OBJECTS if k!=obj]
        result = dict(model=model,object=obj,session=sid,frames=n,checkpoint=step)
        for k,x in p.items():
            error = distance(x,truth).mean(0)
            result[k+'_joint_mrad'], result[k+'_grip_raw'] = error
        for key,options in [('correct',[obj]),('wrong',other),('generic',['object'])]:
            # Average the errors of the two wrong nouns, never the two predictions.
            errors = np.stack([distance(p[k],truth) for k in options])
            delta = np.stack([distance(p[k],p[obj]) for k in options])
            for i,axis in enumerate(('joint','grip')):
                result[key+'_'+axis] = errors[:,:,i].mean()
                result[key+'_shift_'+axis] = delta[:,:,i].mean()
            result[key+'_changed_pct'] = 100*(delta>0).any(2).mean()
        if obj in ('fish','corn'):
            same_length = 'corn' if obj=='fish' else 'fish'
            difference = distance(p[same_length],p[obj])
            result['same_length_joint'], result['same_length_grip'] = distance(p[same_length],truth).mean(0)
            result['same_length_shift_joint'], result['same_length_shift_grip'] = difference.mean(0)
            result['same_length_changed_pct'] = 100*(difference>0).any(1).mean()
        else:
            for key in ('joint','grip','shift_joint','shift_grip','changed_pct'):
                result['same_length_'+key]=None
        output.append(result)
    single = [distance(np.array(r['single']),np.array(r['pred'][r['object']])) for r in rows if 'single' in r]
    print(model, 'frames',len(rows),'single checks',len(single),'difference',np.mean(single,0),
          'original joint diff mrad',np.mean(reference),'same joints %',np.mean(np.array(reference)<1e-8)*100)
    write(model+'-checks.csv',checks)
    return output


def summarize(episodes):
    summary = []
    shared = {r['session'] for r in episodes if r['model']=='all-objects'}
    for model in ['holdout-fish','holdout-pig','holdout-corn','holdout-all','holdout-shared','all-objects','holdout-equal-length']:
        rows = [r for r in episodes if r['model']==model or
                (r['model'].startswith('holdout-') and (model=='holdout-all' or
                  (model=='holdout-shared' and r['session'] in shared) or
                  (model=='holdout-equal-length' and r['object']!='pig')))]
        if not rows:
            continue
        def values(field):
            return np.array([r[field] for r in rows])
        # Preserve the three object counts. All comparisons are paired by recording.
        rng = np.random.default_rng(42)
        groups = [np.flatnonzero(values('object')==k) for k in OBJECTS]
        indices = np.concatenate([rng.choice(g,size=(20000,len(g))) for g in groups if len(g)],axis=1)
        for axis in ['joint','grip']:
            correct = values('correct_'+axis)
            for prompt in (['same_length'] if model=='holdout-equal-length' else ['wrong','generic']):
                alt = values(prompt+'_'+axis)
                diff = alt-correct
                lo,hi = np.quantile(diff[indices].mean(1),[.025,.975])
                row = dict(model=model,episodes=len(rows),frames=values('frames').sum(),axis=axis,
                           contrast=prompt,correct_mae=correct.mean(),alternative_mae=alt.mean(),
                           reduction=diff.mean(),ci_low=lo,ci_high=hi,wins=int((diff>0).sum()),
                           ties=int((diff==0).sum()),shift=values(prompt+'_shift_'+axis).mean(),
                           changed_pct=values(prompt+'_changed_pct').mean())
                summary.append(row)
                print(model,axis,prompt,*[round(row[k],3) for k in list(row)[5:]])
    return summary


if __name__=='__main__':
    episodes = []
    for model in ['holdout-fish','holdout-pig','holdout-corn','all-objects']:
        episodes.extend(collect(model))
    def frames(model):
        return {(r['session'],r['t_ns']):r['action'] for r in
                map(json.loads,(HERE/(model+'.jsonl')).read_text().splitlines())}
    held = {k:v for obj in OBJECTS for k,v in frames('holdout-'+obj).items()}
    assert all(held[k]==v for k,v in frames('all-objects').items())
    write('episodes.csv',episodes)
    write('summary.csv',summarize(episodes))
