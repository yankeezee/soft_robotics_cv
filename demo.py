"""Known synthetic profiles, deliberately not measurements."""
from geometry import Stereo, bend_angle
from math import dist

CAMERA = Stereo(820, 320, 240, 100)
PROFILES = {
    'In-plane specimen': [(0,0,500),(20,0,500),(39,-4,500),(55,-14,500),(66,-29,500)],
    'Out-of-plane specimen': [(0,0,500),(24,0,500),(47,-5,507),(65,-17,521),(78,-33,539)],
}


def make_demo():
    return {(name, 'synthetic'): [CAMERA.reconstruct(*CAMERA.simulate(p)) for p in points]
            for name, points in PROFILES.items()}


if __name__ == '__main__':
    for (name, _), measured in make_demo().items():
        truth = PROFILES[name]
        flat = [(x,y,0.0) for x,y,_ in truth]
        print(f'{name}: 2D={bend_angle(flat):.2f} deg, stereo={bend_angle(measured):.2f} deg, '
              f'ideal numerical error={max(map(dist,truth,measured)):.3g} mm')
