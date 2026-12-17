"""Short CPU leakage and correctness checks on synthetic records."""
import unittest
import numpy as np
import torch
from crossfit import crossfit,normalize

class CrossfitTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        rng=np.random.default_rng(42)
        self.d=dict(ids=np.repeat(np.arange(15),4),subject=np.arange(15)%3,
                    fold=np.arange(15)%5,state=rng.normal(size=(60,13)),y=rng.normal(size=(60,3,7)))
        self.x=normalize(torch.randn(60,4,12))
        self.v=normalize(torch.randn(60,18))

    def predict(self):
        return crossfit(self.d,self.x,self.v,'cpu',False)

    def test_isolation(self):
        base=self.predict()
        held=self.d['fold'][self.d['ids']]==1
        self.d['y'][held]+=4
        changed=self.predict()
        for key in base:
            np.testing.assert_array_equal(changed[key][held],base[key][held])
        self.x[held]=normalize(torch.randn(held.sum(),4,12))
        self.v[held]=normalize(torch.randn(held.sum(),18))
        self.d['state'][held]*=4
        reference=np.flatnonzero(held)[0]
        self.x[reference]=normalize(torch.ones(4,12))
        before=self.predict()
        self.x[reference+1]=normalize(torch.ones(4,12))
        self.d['state'][reference+1]+=10
        after=self.predict()
        for key in base:
            np.testing.assert_allclose(before[key][reference],after[key][reference],atol=1e-6)

    def test_constant(self):
        self.d['y'][:]=5
        self.d['state'][:,6:]=0
        for y in self.predict().values():
            np.testing.assert_allclose(y,5,atol=1e-6)

    def test_single_split(self):
        test=self.d['fold'][self.d['ids']]==1
        out=crossfit(self.d,self.x,self.v,'cpu',False,extended=True,only=1)
        for key,y in self.predict().items():
            np.testing.assert_array_equal(out[key],y[test])
        self.d['y'][test]+=10
        other=crossfit(self.d,self.x,self.v,'cpu',False,extended=True,only=1)
        for key in out:
            np.testing.assert_array_equal(other[key],out[key])

    def test_motion_prior(self):
        x=self.d['state']
        self.d['y'][:,:,:6]=x[:,None,7:]*np.array([1.,3.,5.])[None,:,None]
        self.d['y'][:,:,6]=x[:,[6]]
        for key,y in self.predict().items():
            if 'residual' in key:
                np.testing.assert_allclose(y,self.d['y'],atol=1e-6)

if __name__=='__main__':unittest.main()
