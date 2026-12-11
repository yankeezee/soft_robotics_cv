"""Rectified stereo geometry in mm. No camera driver or external dependencies."""
from dataclasses import dataclass
from math import acos, degrees, dist, isfinite, sqrt
from collections import defaultdict
import csv


@dataclass(frozen=True)
class Stereo:
    focal_px: float
    cx_px: float
    cy_px: float
    baseline_mm: float
    min_disparity_px: float = 1.0
    max_vertical_error_px: float = 2.0

    def __post_init__(self):
        if not all(isfinite(x) for x in vars(self).values()):
            raise ValueError("Non-finite calibration")
        if min(self.focal_px, self.baseline_mm, self.min_disparity_px) <= 0 or self.max_vertical_error_px < 0:
            raise ValueError("Invalid calibration")

    def reconstruct(self, left, right):
        u, v = left
        ur, vr = right
        if not all(map(isfinite, (u, v, ur, vr))):
            raise ValueError("Non-finite pixel")
        d = u - ur
        if d < self.min_disparity_px:
            raise ValueError("Disparity too small or cameras reversed")
        if abs(v - vr) > self.max_vertical_error_px:
            raise ValueError("Vertical mismatch: check pairing and rectification")
        z = self.focal_px * self.baseline_mm / d
        return ((u - self.cx_px) * z / self.focal_px,
                ((v + vr) / 2 - self.cy_px) * z / self.focal_px, z)

    def simulate(self, xyz):
        x, y, z = xyz
        if z <= 0:
            raise ValueError("Point behind cameras")
        pr = self.focal_px / z
        return ((self.cx_px + x * pr, self.cy_px + y * pr),
                (self.cx_px + (x - self.baseline_mm) * pr, self.cy_px + y * pr))


def bend_angle(points):
    """Angle in degrees between first and last segment; not distributed curvature."""
    if len(points) < 3:
        raise ValueError("Need at least three ordered markers")
    a = tuple(y-x for x,y in zip(points[0], points[1]))
    b = tuple(y-x for x,y in zip(points[-2], points[-1]))
    n = sqrt(sum(x*x for x in a) * sum(y*y for y in b))
    if n < 1e-12:
        raise ValueError("Coincident base or tip markers")
    return degrees(acos(max(-1.0, min(1.0, sum(x*y for x,y in zip(a,b))/n))))


def read_rectified(path, calibration):
    """Rows: actuator,sample,marker,ul,vl,ur,vr. Ordered marker numbers start at 0."""
    groups = defaultdict(dict)
    with open(path, newline='', encoding='utf-8-sig') as file:
        for i, row in enumerate(csv.DictReader(file), 2):
            try:
                key = (row["actuator"].strip(), row["sample"].strip())
                marker = int(row["marker"])
                if not all(key) or marker < 0 or marker in groups[key]:
                    raise ValueError("Empty identifier or invalid/duplicate marker")
                ul, vl, ur, vr = (float(row[n]) for n in ("ul","vl","ur","vr"))
                groups[key][marker] = calibration.reconstruct((ul, vl), (ur, vr))
            except (TypeError, ValueError, KeyError) as err:
                raise ValueError(f"CSV line {i}: {err}") from err
    out = {}
    for key, group in groups.items():
        if len(group) < 3 or sorted(group) != list(range(len(group))):
            raise ValueError(f"{key}: need at least three consecutively numbered markers")
        out[key] = [group[i] for i in range(len(group))]
    if not out:
        raise ValueError("No marker measurements")
    return out


def write_xyz(path, groups):
    with open(path, 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['actuator','sample','marker','x_mm','y_mm','z_mm'])
        for (actuator, sample), points in groups.items():
            for i, point in enumerate(points):
                writer.writerow((actuator,sample,i,*[f'{x:.6f}' for x in point]))
