"""Evaluate alternate instructions with unchanged, synchronized real observations."""
import json, csv, hashlib, time
from pathlib import Path
import numpy as np
from evaluate import load_predictor
from observation import read_observation
from study import PROJECT, RESULTS, split_dir, OBJECTS
from result_paths import image_root
from verify_series import weights_sha, csv_rows

out=Path('prompts/grounding')
index=json.loads((out/'index.json').read_text())
motion=np.load(out/'motion.npz')
def frames(i,rec):
    pose=motion[str(i)+'pose']
    initial=rec['rows'][0]['t_ns']
    until=np.flatnonzero(pose[:,3]<280000)
    end=min(1.,pose[until[0],0] if len(until) else 1.)
    keep=[r for r in rec['rows'] if (r['t_ns']-initial)*1e-9<end]
    if not keep:
        return []
    chosen=[keep[0]]
    if rec['part']!='train':
        for t in (.25,.5,.75):
            matches=[r for r in keep if (r['t_ns']-initial)*1e-9>=t]
            if matches and matches[0]!=chosen[-1]:
                chosen.append(matches[0])
    return chosen

def run(tag):
    name,_,epoch=tag.partition('@')
    meta,=[r for r in csv_rows(RESULTS/'study/epochs.csv') if r['experiment']==name
           and (int(r['epoch'])==int(epoch) if epoch else r['selected']=='True')]
    run=PROJECT/'runs'/('study-'+name)
    weights=run/('checkpoint-'+meta['checkpoint'])
    assert weights_sha(weights,split_dir(name))==meta['sha256']
    scenes=[(i,r) for i,rec in enumerate(index)
            if name=='all-objects' or rec['session'].startswith(name.split('-')[-1]+'/')
            for r in frames(i,rec)]
    if epoch:
        scenes=[(i,r) for i,r in scenes if index[i]['part']!='train']
    dest=out/(tag+'.jsonl')
    done=0
    if dest.exists():
        for line in dest.read_text().splitlines():
            old=json.loads(line)
            i,r=scenes[done]
            assert old['i']==i and old['t_ns']==r['t_ns'] and old['model']==name and old['step']==meta['checkpoint']
            done+=1
    print(name,len(scenes),'resume',done,'frames')
    if done==len(scenes):return
    predict=load_predictor(run,weights)
    t0=time.time()
    with dest.open('a') as f:
        for j,(i,r) in enumerate(scenes[done:],done):
            im=read_observation(image_root(split_dir('all-objects')),r)
            tasks={k:f'pick up the {k} from the table and place it on the plate marked with a cross'
                   for k in (*OBJECTS,'object')}
            assert r['instruction']==tasks[r['object']]
            vals={k:predict(im,t).tolist() for k,t in tasks.items()}
            if j%20==0:
                assert np.array_equal(vals['fish'],predict(im,tasks['fish']))
            pred=np.array(list(vals.values()))
            assert pred.shape==(4,7) and np.isfinite(pred).all()
            row=dict(i=i,model=name,step=meta['checkpoint'],part=index[i]['part'],session=r['session'],
                     t_ns=r['t_ns'],image=r['image'],secondary=r['image_secondary'],pred=vals,
                     pixels_sha256=hashlib.sha256(im.tobytes()).hexdigest())
            print(json.dumps(row),file=f,flush=True)
            if j%10==0:print(name,j+1,len(scenes),round(time.time()-t0,1))
    print('FINISHED',name)

if __name__=='__main__':
    import sys,torch,gc
    for name in sys.argv[1:]:
        run(name)
        gc.collect()
        torch.cuda.empty_cache()
    print('COMPLETE')
