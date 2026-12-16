"""Episode-balanced metrics and paired, object-stratified confidence intervals."""
from pathlib import Path
import csv
import json
import numpy as np
from cohort import load_data, NOUNS, HORIZONS

AXES=('joints_mrad','grip_raw')


def write(path,rows):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with Path(path).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def errors(x,y):
    err=np.abs(x-y)
    return np.stack((1000*err[...,:6].mean(-1),err[...,6]),axis=-1)


def bootstrap(subject,n=20000):
    rng=np.random.default_rng(42)
    groups=[np.flatnonzero(subject==k) for k in range(3)]
    selections=np.concatenate([rng.choice(g,size=(n,len(g))) for g in groups if len(g)],axis=1)
    return np.array([np.bincount(ix,minlength=len(subject)) for ix in selections],dtype=float)/len(subject)


def comparison(ref,alt,weights):
    diff=ref-alt
    boot=weights@diff
    relative=100*boot/(weights@ref)
    low,high=np.quantile(boot,[.025,.975])
    pl,ph=np.quantile(relative,[.025,.975])
    return dict(n=len(ref),reference_mae=ref.mean(),model_mae=alt.mean(),delta=diff.mean(),ci_low=low,ci_high=high,
                gain_pct=100*diff.mean()/ref.mean(),pct_ci_low=pl,pct_ci_high=ph,
                wins=int((diff>0).sum()),ties=int((diff==0).sum()),median_delta=np.median(diff))


def controls(d):
    y=d['y']
    state=d['state']
    constant=np.zeros_like(y)
    constant[:,:,6]=state[:,[6]]
    linear=constant.copy()
    linear[:,:,:6]=state[:,None,7:]*np.array(HORIZONS)[None,:,None]/100
    return dict(still=constant,velocity=linear)


def aggregate(d,err):
    return np.stack([err[d['ids']==i].mean(0) for i in range(len(d['sessions']))])


def summarize(d,pred,clusters=None):
    y=d['y']
    assert all(v.shape==y.shape and np.isfinite(v).all() for v in pred.values())
    for k in np.unique(d['fold']):
        test=(d['fold']==k)[d['ids']]
        ref=np.median(y[~test],axis=0)
        np.testing.assert_array_equal(pred['median'][test],np.broadcast_to(ref,y[test].shape))
    methods=['median','still','velocity','state','vision','vision_state','generic_fit','vla','vla_state',
             'state_residual','vision_state_residual','vla_state_residual']
    extra=['generic_state','vision_state_id','generic_state_residual','vision_state_id_residual']
    methods.extend(k for k in extra if k in pred)
    err={k:errors(pred[k],y) for k in methods}
    shifts=[]
    for name in ['vla','vla_state','vla_state_residual']:
        alt=np.stack([pred[name+'_'+k] for k in NOUNS[:3]],1)
        ix=d['subject'][d['ids']]
        np.testing.assert_allclose(alt[np.arange(len(y)),ix],pred[name],atol=1.e-5,rtol=1.e-4)
        other=alt[np.arange(3)[None,:]!=ix[:,None]].reshape(len(y),2,*y.shape[1:])
        err[name+'_wrong']=errors(other,y[:,None]).mean(1)
        err[name+'_object']=errors(pred[name+'_object'],y)
        methods.extend([name+'_wrong',name+'_object'])
        delta=aggregate(d,errors(other,pred[name][:,None]).mean(1))
        for i,k in enumerate(d['sessions']):
            for j,h in enumerate(HORIZONS):
                shifts.append(dict(model=name,session=k,horizon=h,joint_mrad=delta[i,j,0],grip_raw=delta[i,j,1]))
    write('prompt_shift.csv',shifts)
    means={k:aggregate(d,e) for k,e in err.items()}
    episodes=[]
    for i,session in enumerate(d['sessions']):
        for j,h in enumerate(HORIZONS):
            for a,axis in enumerate(AXES):
                episodes.append(dict(session=session,object=NOUNS[d['subject'][i]],fold=d['fold'][i],part=d['part'][i],
                    frames=(d['ids']==i).sum(),horizon=h,axis=axis,**{k:means[k][i,j,a] for k in methods}))
    write('by_episode.csv',episodes)
    metrics=[]; diffs=[]; sensitivity=[]
    weights=bootstrap(d['subject'])
    pairs=[(base,model) for base in ('median','still','velocity','state') for model in ('vla','vla_state')]
    pairs+=[('vision','vla'),('vision_state','vla_state'),('generic_fit','vla'),('vla','vla_state')]
    pairs+=[(k+s,k) for k in ['vla','vla_state'] for s in ['_wrong','_object']]
    pairs+=[(k,'vla_state_residual') for k in ('median','velocity','still','state','state_residual',
              'vision_state_residual','vla_state_residual_wrong','vla_state_residual_object')]
    pairs+=[(k,'vla_state'+('_residual' if k.endswith('_residual') else '')) for k in extra if k in pred]
    clustered=[]
    if clusters is not None:
        counts=bootstrap(np.zeros(len(np.unique(clusters)),int))[:,clusters]
        cluster_weights=counts/counts.sum(axis=1,keepdims=True)
    groups={'all':np.ones(len(d['sessions']),bool)}
    groups.update({noun:d['subject']==k for k,noun in enumerate(NOUNS[:3])})
    groups.update({f'fold{k}':d['fold']==k for k in np.unique(d['fold'])})
    for a,axis in enumerate(AXES):
        for j,h in enumerate(HORIZONS):
            for name in methods:
                score=means[name][:,j,a]
                metrics.append(dict(axis=axis,horizon=h,model=name,episode_mae=score.mean(),
                                    frame_mae=err[name][:,j,a].mean(),**{k:score[g].mean() for k,g in groups.items() if k!='all'}))
            for base,model in pairs:
                ref=means[base][:,j,a]
                alt=means[model][:,j,a]
                diffs.append(dict(axis=axis,horizon=h,reference=base,model=model,**comparison(ref,alt,weights)))
                if clusters is not None:
                    clustered.append(dict(axis=axis,horizon=h,reference=base,model=model,
                        layouts=len(set(clusters)),**comparison(ref,alt,cluster_weights)))
                for group,mask in groups.items():
                    sensitivity.append(dict(axis=axis,horizon=h,reference=base,model=model,group=group,
                        episodes=int(mask.sum()),ref_mae=ref[mask].mean(),mae=alt[mask].mean(),
                        gain_pct=100*(1-alt[mask].mean()/ref[mask].mean())))
    write('metrics.csv',metrics)
    write('contrasts.csv',diffs)
    if clustered:write('clustered.csv',clustered)
    write('subgroups.csv',sensitivity)
    curves=[]
    for model in ('vla','vla_state'):
        for a,axis in enumerate(AXES):
            base=means['median'][:,:,a]; score=means[model][:,:,a]
            boot=100*(1-weights@score/(weights@base))
            gain=100*(1-score.mean(0)/base.mean(0))
            for j in (1,2):
                lo,hi=np.quantile(boot[:,j]-boot[:,0],[.025,.975])
                curves.append(dict(model=model,axis=axis,ms=HORIZONS[j],gain100=gain[0],gain=gain[j],
                                   gain_diff_pp=gain[j]-gain[0],ci_low=lo,ci_high=hi))
    write('horizon_gain.csv',curves)
    for r in diffs:
        if r['reference']=='median' or r['reference']=='state' and r['model']=='vla_state':
            print(r['axis'],r['horizon'],r['reference'],r['model'],*[round(r[k],3) for k in
                ('reference_mae','model_mae','gain_pct','pct_ci_low','pct_ci_high','wins')])
    return means


def native(d,records):
    """Compare first-epoch native models on identical session/image/timestamp keys."""
    path=Path('../study-all-objects/eval_test_all_checkpoint-282')
    base=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))['by_session']
    original={(r['session'],r['image']):r for r in read(str(path)+'_frames.csv')}
    data=[json.loads(line) for line in Path('native.jsonl').read_text().splitlines()]
    assert len(set(r['sha256'] for r in data))==1
    updated={(r['session'],r['image']):r for r in data}
    assert len(data)==len(updated)==len(original)==463 and original.keys()==updated.keys()
    test=np.flatnonzero(d['part'][d['ids']]=='test')
    train=d['part'][d['ids']]=='train'
    assert len(test)==463 and train.sum()==4505
    med=np.median(d['y'][train],axis=0)
    with np.load('matched.npz') as saved:
        matched={k:saved[k] for k in ('median','state','vision_state','vision','vla','vla_state')}
    np.testing.assert_array_equal(matched.pop('median'),np.broadcast_to(med,d['y'][test].shape))
    names=sorted(base)
    assert len(names)==9
    scores=[]; changes=[]
    for name in names:
        ix=[i for i in test if records[i]['session']==name]
        keys=[(name,records[i]['image']) for i in ix]
        target=d['y'][ix]
        for i,key in zip(ix,keys):
            assert records[i]['t_ns']==updated[key]['t_ns']
            np.testing.assert_allclose(updated[key]['target'],d['y'][i,2])
        ref=errors(med,target).mean(0)
        still=errors(controls(d)['still'][ix],target).mean(0)
        speed=errors(controls(d)['velocity'][ix],target).mean(0)
        heads={k:errors(p[np.searchsorted(test,ix)],target).mean(0) for k,p in matched.items()}
        p100=np.array([[float(original[k][f'pred_J{j}_rad']) for j in range(1,7)] for k in keys])
        p500=np.array([updated[k]['pred'][updated[k]['object']] for k in keys])
        mae500=errors(p500,target[:,2]).mean(0)
        mae100=np.array([np.mean(abs(p100-target[:,0,:6]))*1000,base[name]['grip_mae_raw']])
        np.testing.assert_allclose(mae100[0],1000*base[name]['joint_mae_rad'])
        np.testing.assert_allclose(ref[0],[1000*base[name]['median_joint_mae_rad'],base[name]['median_grip_mae_raw']])
        for a,axis in enumerate(AXES):
            for j,mae in [(0,mae100),(2,mae500)]:
                scores.append(dict(session=name,frames=len(ix),horizon=HORIZONS[j],axis=axis,
                    median=ref[j,a],still=still[j,a],velocity=speed[j,a],native=mae[a],
                    **{k:x[j,a] for k,x in heads.items()}))
    write('native_episodes.csv',scores)
    frame_table=[]
    prev=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    for axis in AXES:
        for h in (100,500):
            block=[r for r in scores if r['axis']==axis and r['horizon']==h]
            counts=[r['frames'] for r in block]
            vals={k:np.average([r[k] for r in block],weights=counts)
                  for k in ('median','still','velocity','native',*matched)}
            if h==100:
                for k,old in [('native','model_mae'),('median','train_median_mae')]:
                    np.testing.assert_allclose(vals[k],np.mean(prev[old][:6])*1000 if axis==AXES[0] else prev[old][6])
            frame_table.append(dict(axis=axis,horizon=h,frames=sum(counts),**vals,
                                    gain_pct=100*(1-vals['native']/vals['median'])))
    write('native_frame_weighted.csv',frame_table)
    weights=bootstrap(np.array([NOUNS.index(s.split('/')[0]) for s in names]))
    for axis in AXES:
        for h in (100,500):
            block=[r for r in scores if r['axis']==axis and r['horizon']==h]
            for ref in ['median','still','velocity',*matched]:
                diff=comparison(np.array([r[ref] for r in block]),np.array([r['native'] for r in block]),weights)
                changes.append(dict(axis=axis,horizon=h,reference=ref,**diff))
    write('native_comparison.csv',changes)
    intervals=[]
    for axis in AXES:
        block=[r for r in scores if r['axis']==axis]
        for model in ('native','vla','vla_state'):
            vals=np.array([[r[k] for k in ('median',model)] for r in block]).reshape(9,2,2)
            rel=100*(1-vals[:,:,1].mean(0)/vals[:,:,0].mean(0))
            samples=100*(1-weights@vals[:,:,1]/(weights@vals[:,:,0]))
            lo,hi=np.quantile(samples[:,1]-samples[:,0],[.025,.975])
            intervals.append(dict(axis=axis,model=model,gain100=rel[0],gain500=rel[1],
                                  diff_pp=rel[1]-rel[0],ci_low=lo,ci_high=hi))
    write('native_gain.csv',intervals)
    for r in changes:
        if r['reference']=='median':print('Native',r)
    assert sum(len(r['pred']) for r in data)==532


if __name__=='__main__':
    d,manifest,rows=load_data('../grounding')
    with np.load('labels.npz') as saved:
        for k,x in d.items():np.testing.assert_array_equal(x,saved[k])
    from layouts import layouts
    import os
    clusters,folds=layouts('../grounding/centers.csv')
    root=Path.cwd()
    for folder,files,f in [('.',('crossfit','chronology'),d['fold']),
                           ('transfer',('transfer','held'),d['subject']),
                           ('layouts',('layouts',),folds)]:
        if not Path(files[0]+'.npz').exists():continue
        pred=controls(d)
        for file in files:
            if Path(file+'.npz').exists():
                with np.load(file+'.npz') as saved:pred.update(saved)
        print('Scoring',folder)
        Path(folder).mkdir(exist_ok=True)
        try:
            os.chdir(folder)
            summarize(dict(d,fold=f),pred,clusters)
        finally:
            os.chdir(root)
    if Path('native.jsonl').exists():native(d,rows)
