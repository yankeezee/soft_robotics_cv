"""Generate a synthetic green-bench video. No camera footage is bundled."""
import sys
from pathlib import Path
import math
import cv2 as cv
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.append(str(root / 'bin/opencv-local/audio-decoder-pyav'))
import av

def frame(i):
    image = np.full((640, 360, 3), (83, 121, 34), np.uint8)
    for k in range(0, 640, 12):
        cv.line(image, (0,k), (359,k), (102,146,62), 1)
        cv.line(image, (k,0), (k,639), (102,146,62), 1)
    cv.rectangle(image,(146,214),(359,229),(190,190,190),-1)
    cv.line(image,(176,210),(176,230),(210,210,210),8)
    phase = (1-math.cos(2*math.pi*i/48))/2
    r = round(36+10*phase)
    y = 229+r
    cv.ellipse(image,(176,y),(r,r+3),0,0,360,(215,215,215),-1)
    d = round(17+6*phase)
    for dx,dy in [(-1,-1),(1,-1),(-1,1),(1,1)]:
        cv.circle(image,(176+dx*d,y+dy*d),4,(47,47,47),-1)
    return image

if __name__ == '__main__':
    with av.open(str(root/'bin'/'bench-demo.mp4'), 'w') as movie:
        stream = movie.add_stream('libx264', rate=12)
        stream.width,stream.height,stream.pix_fmt = 360,640,'yuv420p'
        stream.options = {'crf':'16','g':'12'}
        for i in range(97):
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame(i),format='bgr24')):
                movie.mux(packet)
        for packet in stream.encode():
            movie.mux(packet)
