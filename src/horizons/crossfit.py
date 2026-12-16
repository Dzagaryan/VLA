"""Cross-fitted kernel ridge action heads. No labels or features of held-out frames enter fitting."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from cohort import load_data, NOUNS, HERE

def normalize(x):
    return torch.nn.functional.normalize(x,dim=-1)


def embeddings(folder,manifest,keep,device):
    meta=json.loads((folder/'manifest.json').read_text())
    assert meta['frames']==manifest and meta['nouns']==list(NOUNS)
    files=sorted(folder.glob('*.npz'))
    assert [f.name for f in files]==[f'{i:04}.npz' for i in range((len(manifest)+7)//8)]
    all_features={}
    for path in files:
        with np.load(path) as arrays:
            for k in ('vla','vision'):
                all_features.setdefault(k,[]).append(arrays[k])
    def collect(k):
        x=np.concatenate(all_features.pop(k))
        assert np.isfinite(x).all() and len(x)==len(manifest)
        return torch.as_tensor(x[keep],device=device,dtype=torch.float32)
    vis=collect('vision')
    vl=collect('vla')
    assert vl.shape[1:]==(4,8192) and vis.shape[1]%16==0
    # Equal contribution from middle and final language blocks, and from the 16 vision cells.
    vl=normalize(vl.reshape(len(vl),4,2,-1)).flatten(2)/np.sqrt(2)
    vis=normalize(vis.reshape(len(vis),16,-1)).flatten(1)/4
    return vl,vis


def similarity(x,ref):
    # Squared distance between normalized feature vectors.
    return (2-2*x@ref.T).clamp(min=0)


def kernel(d,scale):
    z=d/scale
    return (.5*torch.exp(-z)+.25*torch.exp(-z*.25)+.25*torch.exp(-z*4))


def scale_train(dist,train):
    # Fixed quantile on a deterministic subsample of training examples only.
    ix=train[::max(1,len(train)//512)]
    scale=dist[ix[:,None],ix].median()
    assert scale>1e-8
    return scale


def regress(k,train,test,targets,weights,other=()):
    y=targets[train].double()
    d=k[train[:,None],train].double()
    d=(d+d.T)*.5
    # Weight a short session more per example, capped to avoid single-frame dominance.
    d.diagonal().add_(.15/weights.double())
    z=torch.linalg.cholesky(d)
    rhs=torch.cat([y,torch.ones_like(y[:,:1])],dim=1)
    sol=torch.cholesky_solve(rhs,z)
    intercept=sol[:,:-1].sum(0)/sol[:,-1].sum()
    alpha=sol[:,:-1]-sol[:,[-1]]*intercept
    def predict(block):
        return (block.double()@alpha+intercept).cpu().numpy()
    pred=predict(k[test[:,None],train])
    return pred,[predict(b) for b in other]


def crossfit(d,vl,vis,device,log=True,extended=False,only=None):
    ids=d['ids']
    n=len(ids)
    subject=d['subject'][ids]
    folds=d['fold'][ids]
    state=d['state']
    y=d['y']
    picked=vl[torch.arange(n,device=device),torch.tensor(subject,device=device)]
    y_flat=torch.tensor(y.reshape(n,-1),device=device,dtype=torch.float64)
    from cohort import HORIZONS
    linear=np.zeros_like(y)
    linear[:,:,:6]=state[:,None,7:]*np.array(HORIZONS)[None,:,None]/100
    linear[:,:,6]=state[:,[6]]
    trend=torch.tensor(linear.reshape(n,-1),device=device,dtype=torch.float64)
    outputs={}
    seen=np.zeros(n,int)
    start=time.monotonic()
    # Row-local feature transforms. Only training columns are used for fits or predictions.
    dv=similarity(picked,picked)
    di=similarity(vis,vis)
    dg=similarity(vl[:,3],vl[:,3])
    for fold in sorted(set(folds)):
        if only is not None and fold!=only:continue
        tr=np.flatnonzero(folds!=fold)
        te=np.flatnonzero(folds==fold)
        assert not set(ids[te]).intersection(ids[tr])
        train=torch.tensor(tr,device=device)
        test=torch.tensor(te,device=device)
        counts=np.bincount(ids[tr])[ids[tr]]
        w=1/np.sqrt(counts)
        w=np.clip(w/w.mean(),.25,4)
        weight=torch.tensor(w,device=device)
        seen[te]+=1
        def put(name,pred):
            out=outputs.setdefault(name,np.full_like(y,np.nan))
            out[te]=np.broadcast_to(pred,(len(te),y.shape[1]*7)).reshape(len(te),-1,7)
        put('median',np.median(y[tr],axis=0).ravel())
        def solve(name,k,others=()):
            residual=name in ('state','vision_state','vla_state','generic_state','vision_state_id')
            target=torch.cat((y_flat,y_flat-trend),dim=1) if residual else y_flat
            pred,alt=regress(k,train,test,target,weight,others)
            nout=y_flat.size(1)
            put(name,pred[:,:nout])
            if residual:
                put(name+'_residual',pred[:,nout:]+linear[te].reshape(len(te),-1))
            for noun,p in zip(NOUNS,alt):
                put(name+'_'+noun,p[:,:nout])
                if residual:
                    put(name+'_residual_'+noun,p[:,nout:]+linear[te].reshape(len(te),-1))
        # Standardize state from the training block only.
        s=torch.tensor((state-state[tr].mean(0))/np.maximum(state[tr].std(0),1e-6),
                       device=device,dtype=torch.float32)
        ds=torch.cdist(s,s).square()
        ks=kernel(ds,scale_train(ds,train))
        solve('state',ks)
        ki=kernel(di,scale_train(di,train))
        solve('vision',ki)
        solve('vision_state',(ki+ks+ki*ks)/3)
        kg=kernel(dg,scale_train(dg,train))
        solve('generic_fit',kg)
        if extended:
            solve('generic_state',(kg+ks+kg*ks)/3)
            code=torch.as_tensor(subject,device=device)
            same=(code[:,None]==code[None,:]).float()
            vs=(ki+ks+ki*ks)/3
            solve('vision_state_id',(vs+same+vs*same)/3)
        scale=scale_train(dv,train)
        kv=kernel(dv,scale)
        other=[kernel(similarity(vl[test,i],picked[train]),scale) for i in range(4)]
        solve('vla',kv,other)
        st=ks[test[:,None],train]
        solve('vla_state',(kv+ks+kv*ks)/3,[(b+st+b*st)/3 for b in other])
        if log:print('fold',fold,'train/test',len(tr),len(te),'elapsed',round(time.monotonic()-start,1),flush=True)
    wanted=(folds==only) if only is not None else np.ones(n,bool)
    assert wanted.any() and (seen==wanted.astype(int)).all()
    outputs={k:v[wanted] for k,v in outputs.items()}
    subject=subject[wanted]
    for name in ['vla','vla_state','vla_state_residual']:
        for k,noun in enumerate(NOUNS[:3]):
            take=subject==k
            np.testing.assert_allclose(outputs[name][take],outputs[name+'_'+noun][take],atol=1.e-5,rtol=1.e-4)
    for a in outputs.values():
        assert np.isfinite(a).all()
    return outputs


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HERE)
    parser.add_argument('--source',type=Path,default=HERE.parent/'prompts/grounding')
    args=parser.parse_args()
    torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    d,manifest,records=load_data(args.source)
    x,v=embeddings(args.root/'features',manifest,d['keep'],device)
    print('features',x.shape,v.shape,device,flush=True)
    outputs=crossfit(d,x,v,device)
    np.savez_compressed(args.root/'crossfit.npz',**outputs)
    print('CROSSFIT_OK',len(outputs),len(records))
