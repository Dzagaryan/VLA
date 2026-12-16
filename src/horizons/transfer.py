"""Train only on the two other targets, then repeat for each of the three targets."""
import numpy as np
import torch
from cohort import load_data, HERE, NOUNS
from crossfit import embeddings, crossfit


def by_target(d):
    folds=d['subject'].copy()
    for i,k in enumerate(NOUNS[:3]):
        held=folds==i
        assert set(d['subject'][~held])==set(range(3))-{i}
        print(k,'train/test episodes',len(held)-held.sum(),held.sum(),
              'test frames',held[d['ids']].sum())
    return dict(d,fold=folds)


if __name__=='__main__':
    torch.set_num_threads(3)
    d,manifest,rows=load_data(HERE.parent/'prompts/grounding')
    x,v=embeddings(HERE/'features',manifest,d['keep'],'cpu')
    output=crossfit(by_target(d),x,v,'cpu')
    np.savez_compressed(HERE/'transfer.npz',**output)
    print('TRANSFER_COMPLETE',len(output),len(rows))
