"""Directional analysis on the same scenes as the previous three-object study.
Run from the exported grounding directory with horizons on PYTHONPATH.
"""
from pathlib import Path
import numpy as np
import csv
import json
from cohort import load_data, NOUNS, HORIZONS
from geometry import targets, fk, m, labels, idx
from assess import angular, unit, stats, write
from geometry import data, features, project as design, picked, uv
from layouts import layouts

ROOT=Path('../horizons')


def calibration(folds):
    maps={}
    for f in np.unique(folds):
        train=np.flatnonzero(folds!=f)
        a=np.concatenate([data[i][::8] for i in train])
        X=features(np.deg2rad(a[:,1:7]))
        weights=np.linalg.solve(X.T@X+.001*np.eye(X.shape[1]),X.T@a[:,7:9])
        keep=[i for i in train if data[i][np.argmin(abs(data[i][:,0])),9]>=280]
        w=np.linalg.lstsq(design(uv[keep,labels[keep]]),picked[keep,7:9],rcond=None)[0]
        centers=(design(uv.reshape(-1,2))@w).reshape(-1,3,2)
        for i in np.flatnonzero(folds==f):
            maps[i]=(lambda q,b=weights: features(q)@b,centers[i])
    return maps


def project(k,scene,pred,h,maps=None):
    i=scene['i']
    offset=scene['t_ns']-idx[i]['rows'][0]['t_ns']
    raw=m[str(i)+'joints']
    ts=np.rint(raw[:,0]*1.e9).astype('int64')
    j=np.searchsorted(ts,offset,side='right')-1
    assert 0<=offset-ts[j]<=20_000_000
    q=np.deg2rad(raw[j,1:]/1000)
    pose=m[str(i)+'pose']
    def at(millis):
        return np.array([np.interp(offset/1e9+millis/1000,pose[:,0],p) for p in pose[:,1:3].T])/1000
    origin=at(0)
    forward,centers=maps[i] if maps else (fk,targets[i])
    new=forward(q+pred[:,:6])-forward(q[None,:])
    true=at(h)-origin
    fke=np.linalg.norm(new[-1]-true)
    new[-1]=true
    return dict(i=i,label=labels[i],vec=new,u=unit(centers-origin),fk_error_mm=fke,source=k)


def score_group(name,h,scenes,group,details,metrics):
    if not scenes:return
    count=stats(scenes,group)
    print(name,h,group,flush=True)
    choice=np.stack([angular(r)[0][:3] for r in scenes])
    diffs=[]
    for r in scenes:
        ids,cos=angular(r)
        cos[np.linalg.norm(r['vec'],axis=1)<1]=0
        # Mean improvement of directional alignment versus shuffled nouns, retaining pauses.
        c=cos[:3]
        diffs.append(c.diagonal().mean()-c.mean())
        for j,k in enumerate([*NOUNS,'operator']):
            details.append(dict(model=name,ms=h,group=group,session=idx[r['i']]['session'],
                       prompt=k,demo=NOUNS[r['label']],closest=NOUNS[ids[j]] if ids[j]>=0 else 'still',
                       dx_mm=r['vec'][j,0],dy_mm=r['vec'][j,1],id=r['i']))
    metrics.append(dict(model=name,ms=h,**count,
                    different_targets=sum(len(set(row)-{-1})>1 for row in choice),
                    same_moving=sum(len(set(row))==1 and row[0]>=0 for row in choice),
                    shuffle_cosine_gain=np.mean(diffs),
                    fk_median_error_mm=np.median([r['fk_error_mm'] for r in scenes])))


def main():
    d,_,records=load_data('.')
    keys={(r['session'],r['t_ns']):i for i,r in enumerate(records)}
    early=list(map(json.loads,Path('all-objects.jsonl').read_text().splitlines()))
    first=[r for r in early if r['t_ns']==idx[r['i']]['rows'][0]['t_ns'] and (r['session'],r['t_ns']) in keys]
    assert len(first)==76
    held=[r for r in first if r['part']=='test']
    assert len(held)==9
    selected={int(r['id']):float(r['time']) for r in csv.DictReader(open('all-objects-directed.csv'))}
    directed=[r for r in early if r['i'] in selected and abs(
        (r['t_ns']-idx[r['i']]['rows'][0]['t_ns'])/1e9-selected[r['i']])<1e-6]
    assert len(directed)==6
    details=[]; metrics=[]
    _,folds=layouts('centers.csv')
    for group,source,f in [('oof','crossfit',d['fold']),('transfer','transfer',d['subject']),
                           ('layouts','layouts',folds)]:
        if not (ROOT/(source+'.npz')).exists():continue
        maps=calibration(f)
        with np.load(ROOT/(source+'.npz')) as predictions:
            for name in ['vla','vla_state','vla_state_residual']:
                pred=np.stack([predictions[name+'_'+k] for k in NOUNS]+[d['y']],1)
                for j,h in enumerate(HORIZONS):
                    rows=[]
                    for scene in first:
                        k=keys[scene['session'],scene['t_ns']]
                        rows.append(project(k,scene,pred[k,:,j],h,maps))
                    score_group(name,h,rows,group,details,metrics)
    for h in [100,500]:
        if h==500 and not (ROOT/'native.jsonl').exists():continue
        output=early if h==100 else list(map(json.loads,(ROOT/'native.jsonl').read_text().splitlines()))
        by_key={(r['session'],r['t_ns']):r for r in output}
        for group,source in [('test',held),('directed100',directed)]:
            rows=[]
            for scene in source:
                key=scene['session'],scene['t_ns']
                k=keys[key]
                row=by_key[key]
                assert row['pixels_sha256']==scene['pixels_sha256']
                pred=np.stack([row['pred'][noun] for noun in NOUNS]+[d['y'][k,HORIZONS.index(h)]])
                rows.append(project(k,scene,pred,h))
            score_group('native',h,rows,group,details,metrics)
    write(ROOT/'directional.csv',metrics)
    write(ROOT/'directions.csv',details)


if __name__=='__main__':main()
