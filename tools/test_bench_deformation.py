"""Synthetic controls for the fixed green-bench view. Run with python -B tools/test_bench_deformation.py."""
import unittest
import cv2 as cv
import numpy as np
from bench_clock import align
from bench_shape import metrics, mount, four_marks, body_centerline, end_face


def fixture(spacing=17, remove_last=False, short=False):
    image=np.full((640,360,3),(100,140,48),np.uint8)
    cv.rectangle(image,(146,214),(350,229),(190,190,190),-1)
    if short:
        cv.rectangle(image,(163,224),(188,318),(215,215,215),-1)
    else:
        cv.ellipse(image,(176,267),(36,39),0,0,360,(215,215,215),-1)
        for k,(dx,dy) in enumerate([(-1,-1),(1,-1),(-1,1),(1,1)]):
            if k!=3 or not remove_last:
                cv.circle(image,(176+dx*spacing,267+dy*spacing),4,(47,47,47),-1)
    return image


class BenchTests(unittest.TestCase):
    def test_rotated_end_plate_and_outlet(self):
        frame = np.full((130, 140, 3), (100, 140, 48), np.uint8)
        mask = np.zeros(frame.shape[:2], np.uint8)
        mask[50:83, 20:101] = 1
        frame[50:83, 101:105] = 42
        np.testing.assert_allclose(end_face(frame, mask, (99, 80)), (102.5, 66), atol=1)
        mask.fill(0)
        mask[10:89, 34:66] = 1
        mask[85:89, 66:80] = 1
        mask[89:98, 46:54] = 1
        np.testing.assert_allclose(end_face(frame, mask, (55, 94)), (49.5, 88), atol=1)

    def test_straight_corrugated_body_with_offset_mount(self):
        mask = np.zeros((220, 100), np.uint8)
        mask[10:201, 30:65] = 1
        for y in range(18, 185, 16):
            mask[y:y+5, 58:65] = 0
        mask[188:194, 65:82] = 1
        contour = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0][0]
        path = body_centerline(mask, contour, (54, 10), (47, 199))
        np.testing.assert_array_equal(path[[0, -1]], [(47, 10), (47, 199)])
        self.assertLessEqual(np.abs(path[15:-20, 0] - 47).max(), 4)

    def test_small_lateral_deflection_between_aligned_endpoints(self):
        mask = np.zeros((200, 100), np.uint8)
        rows = np.arange(10, 181)
        mid = np.rint(46 + 3 * np.sin(2 * np.pi * (rows-10) / 170)).astype(int)
        for y, x in zip(rows, mid):
            mask[y, x-18:x+19] = 1
        contour = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0][0]
        path = body_centerline(mask, contour, (54, 10), (46, 180))
        observed = np.interp([52, 138], path[:, 1], path[:, 0])
        np.testing.assert_allclose(observed, [49, 43], atol=1)

    def test_centerline_follows_curved_body(self):
        mask = np.zeros((120, 120), np.uint8)
        cv.ellipse(mask, (90, 20), (65, 65), 0, 90, 180, 1, 21)
        contour = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0][0]
        path = body_centerline(mask, contour, (25, 20), (90, 85))
        stroke = np.zeros_like(mask)
        cv.polylines(stroke, [np.rint(path).astype(np.int32)], False, 1)
        self.assertFalse(np.any((stroke != 0) & (mask == 0)))
        np.testing.assert_array_equal(path[[0, -1]], [(25, 20), (90, 85)])
        self.assertLess(np.linalg.norm(path - (44, 66), axis=1).min(), 4)

    def test_spacing_and_missing_mark(self):
        for spacing in (13,17):
            f=fixture(spacing)
            shape=metrics(f,mount(f))
            self.assertIsNotNone(shape)
            _,mask,c,_=shape
            p=four_marks(f,mask,c)
            self.assertIsNotNone(p)
            self.assertAlmostEqual(np.linalg.norm(p[0]-p[1]),2*spacing,delta=1)
        f=fixture(remove_last=True)
        _,mask,c,_=metrics(f,mount(f))
        self.assertIsNone(four_marks(f,mask,c))

    def test_height_and_missing_body(self):
        f=fixture(short=True)
        anchor=mount(f)
        g,*_=metrics(f,anchor)
        self.assertAlmostEqual(g['height'],319-anchor[1],delta=1)
        self.assertLess(abs(g['angle']),3)
        f[anchor[1]:]=(100,140,48)
        self.assertIsNone(metrics(f,anchor))

    def test_clock_with_distractors(self):
        events=np.array([5,8,15.2,18.2,24.3,27.3,40.5,43.5,48.3,51.3])+500
        genuine=(events-501.3)/.9992
        peaks=np.r_[genuine,[1.25,12.33,26.8,53.01]]
        order=np.argsort(peaks)
        result=align(events,peaks[order],np.full(len(peaks),22.),55)
        self.assertEqual(result['n'],len(events))
        self.assertAlmostEqual(result['offset'],501.3,places=3)


if __name__=='__main__':
    unittest.main()
