from argparse import ArgumentParser
from pathlib import Path
from geometry import Stereo, read_rectified, write_xyz, bend_angle

if __name__ == '__main__':
    p = ArgumentParser(description='Reconstruct ordered marker points from calibrated rectified stereo.')
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    for n in ('focal-px','cx-px','cy-px','baseline-mm'):
        p.add_argument('--'+n,type=float,required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error('Choose a new output file; will not overwrite existing data')
    try:
        g = read_rectified(a.input,Stereo(a.focal_px,a.cx_px,a.cy_px,a.baseline_mm))
        for key, pts in g.items():
            print(f'{key}: {len(pts)} markers, bend {bend_angle(pts):.2f} deg')
        write_xyz(a.output,g)
    except (ValueError,OSError) as exc:
        p.error(str(exc))
