import unittest
from math import dist
from unittest.mock import patch, mock_open
from geometry import Stereo, bend_angle, read_rectified
from demo import CAMERA, PROFILES, make_demo

class Tests(unittest.TestCase):
    def test_roundtrip(self):
        for name, pts in PROFILES.items():
            for a,b in zip(pts,make_demo()[name,'synthetic']):
                self.assertLess(dist(a,b),1e-8)
    def test_unobservable_depth_in_2d(self):
        pts = PROFILES['Out-of-plane specimen']
        self.assertGreater(abs(bend_angle(pts)-bend_angle([(x,y,0) for x,y,z in pts])),5)
    def test_right_angle(self):
        self.assertAlmostEqual(bend_angle([(0,0,0),(1,0,0),(1,1,0)]),90)
    def test_invalid_point(self):
        for left,right in [((2,2),(4,2)),((10,20),(6,3)),((float('nan'),0),(1,0))]:
            with self.assertRaises(ValueError):
                CAMERA.reconstruct(left,right)
    def test_invalid_cal(self):
        with self.assertRaises(ValueError):
            Stereo(0,320,240,100)
    def test_csv_multiple_profiles(self):
        lines = ['actuator,sample,marker,ul,vl,ur,vr']
        for name, pts in PROFILES.items():
            for i,p in reversed(list(enumerate(pts))):
                l,r = CAMERA.simulate(p)
                lines.append(','.join(map(str, (name,'sample-1',i,*l,*r))))
        with patch('builtins.open',mock_open(read_data='\n'.join(lines))):
            groups = read_rectified('ignored', CAMERA)
        self.assertEqual(len(groups),2)
        for (name,_),pts in groups.items():
            self.assertLess(max(map(dist,pts,PROFILES[name])),1e-8)

if __name__ == '__main__':
    unittest.main()
