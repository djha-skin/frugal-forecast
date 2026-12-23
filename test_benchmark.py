import unittest
import numpy as np
import benchmark as b

class BenchmarkTests(unittest.TestCase):
    def test_forecast_origins_and_split(self):
        for h in (1,12):
            y,z,x,origin,target,masks,mu,sd,digest=b.problem(h)
            self.assertTrue(np.all(target-origin==h))
            self.assertTrue(np.all(x[:,0]==z[origin-23]))
            self.assertTrue(np.all(x[:,-1]==z[origin]))
            self.assertTrue(np.all(np.sum(masks,axis=0)==1))
            self.assertEqual(int(masks[1].sum()),168)
            self.assertEqual(int(masks[2].sum()),120)
            self.assertTrue(np.all(target-132<=origin))
    def test_ridge_intercept(self):
        x=np.arange(10.,dtype=float)[:,None]
        w=b.regression(x,2*x[:,0]+3,0.00001)
        np.testing.assert_allclose(b.apply_reg(x,w),2*x[:,0]+3,atol=1e-5)
    def test_reservoir_is_deterministic(self):
        x=np.arange(72.).reshape(3,24)/72
        a,n=b.reservoir_features(x,16,7)
        z,m=b.reservoir_features(x,16,7)
        self.assertEqual(n,m)
        np.testing.assert_array_equal(a,z)
        self.assertEqual(a.shape,(3,17))
    def test_rnn_repeatability(self):
        rng=np.random.default_rng(4)
        x=rng.normal(size=(48,24)); y=x[:,-1]
        tr=np.arange(48)<32; va=~tr
        a,n,e,_=b.rnn_epochs(x,y,tr,va,7,2)
        d,m,f,_=b.rnn_epochs(x,y,tr,va,7,2)
        np.testing.assert_array_equal(a,d)
        self.assertEqual((n,e),(m,f))
        self.assertTrue(np.all(np.isfinite(a)))
if __name__=="__main__":unittest.main()
