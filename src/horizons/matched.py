"""Evaluate the continuous heads on the native LoRA split, excluding validation rows."""
import numpy as np
from cohort import load_data,HERE

def main():
    import torch
    from crossfit import embeddings,crossfit
    torch.set_num_threads(3)
    d,manifest,rows=load_data(HERE.parent/'prompts/grounding')
    mask=d['part'][d['ids']]!='val'
    x,v=embeddings(HERE/'features',manifest,d['keep'][mask],'cpu')
    keep=dict(d,fold=(d['part']=='test').astype(int))
    for k in ('ids','y','state'):keep[k]=d[k][mask]
    out=crossfit(keep,x,v,'cpu',only=1)
    assert len(out['median'])==463 and mask.sum()==4505+463
    np.savez_compressed(HERE/'matched.npz',**out)
    print('MATCHED_COMPLETE')

if __name__=='__main__':main()
