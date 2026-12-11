"""Synthetic controls for contrast-region detection on the spherical actuator."""
import unittest
import cv2 as cv
import numpy as np
from membrane_regions import associate, measure, normalized_sizes

rng=np.random.default_rng(128)
texture=cv.GaussianBlur(rng.normal(0,1,(57,69)).astype(np.float32),(3,3),0)
y,x=np.indices(texture.shape);shape=((x-34)/23)**2+((y-28)/15)**2
tile=np.uint8(np.clip(172-28*np.exp(-1.6*shape)+9*texture*(shape<.85),0,255))
mask=np.zeros((300,320),np.uint8)
cv.circle(mask,(160,150),100,1,-1)
def render(factors,angle=0,shift=(0,0),lighting=0):
    im=np.full(mask.shape,172,np.uint8)
    for (x,y),factor in zip([(118,108),(202,108),(202,192),(118,192)],factors):
        if factor==0:continue
        w=round(69*factor)
        image=cv.resize(tile,(w,57))
        im[y-28:y+29,x-w//2:x-w//2+w]=image
    mat=cv.getRotationMatrix2D((160,150),angle,1)
    mat[:,2]+=shift
    return cv.convertScaleAbs(cv.warpAffine(im,mat,(320,300),borderValue=172),alpha=1,beta=lighting),cv.warpAffine(mask,mat,(320,300),flags=cv.INTER_NEAREST)

def sample(factors, angle=0, shift=(0,0), light=0):
    gray, mask = render(factors, angle, shift, light)
    frame = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
    frame[:,:,0] = np.where(mask, np.clip(gray.astype(float)-37,0,255), gray)
    frame[:,:,2] = np.where(mask, np.clip(gray.astype(float)+8,0,255), gray)
    regions, _ = measure(frame)
    return [r for r in regions if r['selected']], regions


class FourRegionTests(unittest.TestCase):
    def setUp(self):
        cv.setNumThreads(2)
        self.seed, _ = sample([1]*4)
        self.assertEqual(len(self.seed),4)
        self.seed.sort(key=lambda r:r['p'][0]+r['p'][1])

    def changes(self, regions):
        matched = associate(self.seed,regions)
        self.assertIsNotNone(matched)
        return 100*(normalized_sizes(matched)/normalized_sizes(self.seed)-1)

    def test_rigid_motion_and_illumination(self):
        _, regions = sample([1]*4,5,(6,-4),8)
        self.assertLess(float(np.max(np.abs(self.changes(regions)))),1)

    def test_local_shortening(self):
        _, regions = sample([.8,1,1,1])
        changes = self.changes(regions)
        self.assertTrue(np.all(changes[0] < -5))
        self.assertTrue(np.all(np.abs(changes[1:]) < 1))

    def test_missing_membrane(self):
        group, regions = sample([0,1,1,1])
        self.assertFalse(group)
        self.assertIsNone(associate(self.seed,regions))


if __name__ == '__main__':
    unittest.main()
