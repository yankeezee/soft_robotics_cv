"""Cross-check the mobile route and section smoothing against tools/bench_shape.py."""
from io import BytesIO
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from bench_shape import body_centerline, end_face, metrics, mount, resize


def check(classpath, label, mask, anchor, tip):
    contour = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0][0]
    expected = body_centerline(mask, contour, anchor, tip)
    x, y, w, h = cv.boundingRect(contour)
    origin = np.array([x-1, y-1])
    body = np.pad(mask[y:y+h, x:x+w], 1)
    dist = cv.distanceTransform(body, cv.DIST_L2, cv.DIST_MASK_PRECISE)
    header = struct.pack('>iiidd', w+2, h+2, anchor[1]-y+1, *(tip-origin))
    binary = subprocess.check_output(['java','-cp',classpath,'org.actuatorlab.vision.Trace'],
                                     input=header+body.tobytes()+dist.astype('>f4').tobytes())
    stream = BytesIO(binary)
    for _ in range(2):
        length, = struct.unpack('>i', stream.read(4))
        path = np.frombuffer(stream.read(16*length), '>f8').reshape(-1,2) + origin
        stroke = np.zeros_like(mask)
        cv.polylines(stroke, [np.rint(path).astype(np.int32)], False, 1)
        if not np.any((stroke != 0) & (mask == 0)):
            break
    else:
        raise AssertionError('Route leaves the mask')
    np.testing.assert_array_equal(path[[0,-1]], expected[[0,-1]])
    d = cdist(expected, path)
    error = max(d.min(axis=0).max(), d.min(axis=1).max())
    print(f'{label}: max nearest-point error {error:.4f} px')
    assert error <= 1.0


def run(cp):
    mask = np.zeros((120,120), np.uint8)
    cv.ellipse(mask, (90,20), (65,65), 0, 90, 180, 1, 21)
    check(cp, 'quarter turn', mask, (25,20), (90,85))
    mask = np.zeros((200,100), np.uint8)
    for y in range(10,181):
        x = round(46 + 3*np.sin(2*np.pi*(y-10)/170))
        mask[y,x-18:x+19] = 1
    check(cp, 'small bend', mask, (54,10), (46,180))
    mask = np.zeros((220,100), np.uint8)
    mask[10:201,30:65] = 1
    for y in range(18,185,16):
        mask[y:y+5,58:65] = 0
    mask[188:194,65:82] = 1
    check(cp, 'ribs', mask, (54,10), (47,199))
    if len(sys.argv) > 1:
        video = cv.VideoCapture(sys.argv[1])
        try:
            duration_ms = 1000 * video.get(cv.CAP_PROP_FRAME_COUNT) / video.get(cv.CAP_PROP_FPS)
            for ms in (0, min(53300, round(duration_ms / 2))):
                video.set(cv.CAP_PROP_POS_MSEC, ms)
                ok, source = video.read()
                assert ok
                frame = resize(source)
                anchor = mount(frame)
                _, mask, _, tip = metrics(frame, anchor)
                check(cp, f'{ms} ms', mask, anchor, end_face(frame, mask, tip))
        finally:
            video.release()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as work:
        with ZipFile(ROOT / 'tmp/opencv-4.12.0.aar') as aar:
            jar = aar.extract('classes.jar', work)
        subprocess.run(['javac','-cp',jar,'-d',work,ROOT/'mobile/src/Centerline.java',
                        ROOT/'mobile/tests/Trace.java'], check=True)
        run(os.pathsep.join([work, jar]))
