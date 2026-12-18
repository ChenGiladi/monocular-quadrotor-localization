"""Tests of the standalone path, gate, reflection and box algebra."""
import unittest
import numpy as np
import observer as o

K=np.array([[100.,0.,79.5],[0.,100.,59.5],[0.,0.,1.]])

class TestRGBGeometry(unittest.TestCase):
    def setUp(self):
        self.im=np.zeros((120,160,3),np.uint8)
        self.im[53:67,58:102]=[179,35,15]

    def test_box(self):
        p=o.predict(self.im,K)
        for key in ['support','box_body','face_width','shadow_height','height']:
            np.testing.assert_allclose(p[key],[0.,0.,1.22],atol=1e-12)
        np.testing.assert_array_equal(p['support'],o.support_only(self.im,K))

    def test_gate(self):
        im=self.im*0
        self.assertIsNone(o.predict(im,K))
        im[50:52,50:52]=[160,35,10]
        self.assertIsNone(o.predict(im,K))
        im[50,52]=[160,35,10]
        self.assertIsNotNone(o.predict(im,K))
        im[50:52,50:53]=[35,6,2]
        self.assertIsNone(o.predict(im,K))
        self.assertEqual(int(o.shadow_mask(im).sum()),6)
        self.assertIsNotNone(o.predict(im,K,False))

    def test_symmetry(self):
        im=self.im*0
        im[54:66,105:115]=[30,6,2]
        im[53:67,115:159]=[179,35,15]
        for shift in [0,1,7,23]:
            frame=np.roll(im,shift,axis=1)
            frame[:,:shift]=0
            p=o.predict(frame,K)
            q=o.predict(frame[:,::-1],K)
            for key in p:
                np.testing.assert_allclose(p[key]*[-1.,1.,1.],q[key],atol=1e-10)
                self.assertTrue(np.isfinite(p[key]).all())
                self.assertGreater(p[key][2],0.)

    def test_scale(self):
        # A calibrated camera with the same focal length in a larger frame.
        larger=np.pad(self.im,((5,5),(7,7),(0,0)))
        k=K.copy()
        k[0,2]+=7
        k[1,2]+=5
        np.testing.assert_allclose(o.support_only(self.im,K),o.support_only(larger,k))

    def test_partial_arm(self):
        im=self.im*0
        im[56:65]=[180,30,10]
        p=o.support_only(im,K)
        np.testing.assert_allclose(p,[0.,.5*.05/9,.05*100/9])

if __name__=='__main__':
    unittest.main()
