"""Spatial grouping for sensitivity analysis. Centers are never fed to the models."""
import numpy as np


def layouts(path):
    raw=np.loadtxt(path,skiprows=1,delimiter=',')
    assert np.array_equal(raw[:,0],np.arange(89))
    uv=raw[:,1:].reshape(-1,3,2)
    near=np.linalg.norm(uv[:,None]-uv[None,:],axis=-1).max(-1)<=20
    groups=np.arange(len(uv))
    for a,b in zip(*np.where(near)):
        groups[groups==groups[b]]=groups[a]
    _,g,size=np.unique(groups,return_inverse=True,return_counts=True)
    total=np.zeros(5,int)
    folds=np.full(len(uv),-1)
    for k in np.argsort(-size,kind='stable'):
        b=total.argmin()
        folds[g==k]=b
        total[b]+=size[k]
    assert (folds>=0).all() and (folds[:,None]==folds[None,:])[near].all()
    return g,folds


if __name__=='__main__':
    import torch
    from cohort import load_data,HERE
    from crossfit import embeddings,crossfit
    torch.set_num_threads(3)
    d,manifest,rows=load_data(HERE.parent/'prompts/grounding')
    x,v=embeddings(HERE/'features',manifest,d['keep'],'cpu')
    groups,folds=layouts(HERE/'centers.csv')
    print('Layout groups',len(set(groups)),np.bincount(folds))
    for mode,f in [('layouts',folds),('held',d['subject']),('chronology',d['fold'])]:
        print(mode,flush=True)
        out=crossfit(dict(d,fold=f),x,v,'cpu',extended=True)
        if mode!='layouts':
            with np.load(HERE/('transfer.npz' if mode=='held' else 'crossfit.npz')) as saved:
                for k in saved.files:
                    np.testing.assert_allclose(out[k][...,:6],saved[k][...,:6],atol=1.e-4)
                    np.testing.assert_allclose(out[k][...,6],saved[k][...,6],atol=10.)
            out={k:a for k,a in out.items() if k.startswith(('generic_state','vision_state_id'))}
        np.savez_compressed(HERE/(mode+'.npz'),**out)
    print('LAYOUTS_COMPLETE')
