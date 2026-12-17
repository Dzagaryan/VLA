"""Spatial readout on first frames. Requires center labels during training only."""
import numpy as np
from layouts import layouts
from score import write, NOUNS, bootstrap


def kernel(x):
    x=x.astype(float)
    x=x/np.linalg.norm(x,axis=-1,keepdims=True)
    x=x.reshape(len(x),-1)/np.sqrt(x.shape[1])
    return np.maximum(0,2-2*x@x.T)


def predict(k,tr,te,y):
    K=k[np.ix_(tr,tr)]
    rhs=np.column_stack([y[tr],np.ones(len(tr))])
    sol=np.linalg.solve(K+.15*np.eye(len(tr)),rhs)
    bias=sol[:,:-1].sum(0)/sol[:,-1].sum()
    return (k[np.ix_(te,tr)]@(sol[:,:-1]-sol[:,[-1]]*bias)+bias).argmax(1)


def main():
    centers='../grounding/centers.csv'
    g,f=layouts(centers)
    a=np.load('early.npz')
    ids=a['ids']
    uv=np.loadtxt(centers,skiprows=1,delimiter=',')[ids,1:].reshape(-1,3,2)
    order=np.argsort(np.argsort(uv[:,:,0],axis=1),axis=1)
    gaps=np.diff(np.sort(uv[:,:,0],axis=1),axis=1).min(1)
    assert len(set(ids))==77
    feat=a['vla'][:,:3].reshape(-1,2,4096)
    d=kernel(feat)
    v=kernel(a['vision'].reshape(len(ids),16,-1)).repeat(3,0).repeat(3,1)
    noun=np.tile(np.arange(3),len(ids))
    same=(noun[:,None]==noun[None,:]).astype(float)
    folds=f[ids].repeat(3)
    y=np.eye(3)[order.reshape(-1)]
    preds={}
    for b in np.unique(folds):
        tr=np.flatnonzero(folds!=b)
        te=np.flatnonzero(folds==b)
        assert not set(g[ids][te//3]) & set(g[ids][tr//3])
        def rbf(x):
            z=x/np.median(x[np.ix_(tr,tr)])
            return .5*np.exp(-z)+.25*np.exp(-z*.25)+.25*np.exp(-z*4)
        visual=rbf(v)
        methods=dict(noun=same,vision=visual,vision_id=(visual+same+visual*same)/3,vla=rbf(d))
        for name,k in methods.items():
            preds.setdefault(name,np.full(len(y),-1))[te]=predict(k,tr,te,y)
    assert all((pred>=0).all() for pred in preds.values())
    rows=[]
    for j,i in enumerate(ids):
        for k in range(3):
            rows.append(dict(scene=i,layout=g[i],fold=f[i],gap_px=gaps[j],prompt=NOUNS[k],rank=order[j,k],
                            **{m:p[3*j+k] for m,p in preds.items()}))
    write('probe_frames.csv',rows)
    summary=[]
    for limit in [1,20]:
        take=gaps>=limit
        ix,grp=np.unique(g[ids][take],return_inverse=True)
        weights=bootstrap(np.zeros(len(ix),int))[:,grp]
        weights/=weights.sum(1,keepdims=True)
        scores={m:p.reshape(-1,3)[take]==order[take] for m,p in preds.items()}
        for name,hit in scores.items():
            diff=100*(hit.astype(float)-scores['noun']).mean(1)
            lo,hi=np.quantile(weights@diff,[.025,.975])
            summary.append(dict(model=name,gap_px=limit,layouts=len(ix),scenes=len(hit),hits=hit.sum(),
                n=hit.size,accuracy_pct=100*hit.mean(),all_three=hit.all(1).sum(),vs_noun_pp=diff.mean(),lo=lo,hi=hi))
            print(name,limit,len(ix),hit.sum(),hit.size,round(hit.mean()*100,2),hit.all(1).sum(),round(lo,2),round(hi,2))
    write('probe.csv',summary)


if __name__=='__main__':main()
