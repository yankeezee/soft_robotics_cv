"""Validation and CSV export for manually marked, rectified stereo images."""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
import csv
import json

from geometry import Stereo, bend_angle


MIN_MARKERS = 3
MAX_MARKERS = 6
SYNTHETIC_DIR = Path(__file__).resolve().parent / "synthetic_target"
SYNTHETIC_IMAGES = tuple(SYNTHETIC_DIR / f"{side}.png" for side in ("left", "right"))
SYNTHETIC_CALIBRATION = SYNTHETIC_DIR / "calibration.json"


@dataclass(frozen=True)
class Calibration:
    stereo: Stereo
    image_size: tuple[int, int]
    source: str = "imported"

    @classmethod
    def from_file(cls, path):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("Calibration must be a UTF-8 JSON object") from exc
        if not isinstance(data, dict):
            raise ValueError("Calibration must be a JSON object")

        size = tuple(data.get(name) for name in ("width_px", "height_px"))
        if any(type(value) is not int or value < 1 for value in size):
            raise ValueError("Calibration needs positive integer width_px and height_px")

        required = ("focal_px", "cx_px", "cy_px", "baseline_mm")
        optional = ("min_disparity_px", "max_vertical_error_px")
        params = {name: data.get(name) for name in required}
        params.update((name, data[name]) for name in optional if name in data)
        for name, value in params.items():
            if type(value) not in (int, float) or not (-float("inf") < value < float("inf")):
                raise ValueError(f"Calibration needs a finite numeric {name}")

        source = data.get("source", "imported")
        if source not in ("imported", "synthetic"):
            raise ValueError("Calibration source must be imported or synthetic")
        return cls(Stereo(**params), size, source)

    def check_sizes(self, left_size, right_size):
        if left_size != right_size:
            raise ValueError(f"Left and right images have different sizes ({left_size} / {right_size})")
        if left_size != self.image_size:
            raise ValueError(f"Images are {left_size}, calibration expects {self.image_size}")


@dataclass(frozen=True)
class Measurement:
    sample: str
    source: str
    left: tuple
    right: tuple
    points: tuple
    bend_deg: float


def measure(sample, calibration, left, right, *, synthetic_images=False):
    sample = sample.strip()
    if not sample or any(not ch.isprintable() for ch in sample):
        raise ValueError("Enter a sample ID using printable characters")
    if len(left) != len(right):
        raise ValueError("Finish the last left/right marker pair")
    if not MIN_MARKERS <= len(left) <= MAX_MARKERS:
        raise ValueError(f"Mark {MIN_MARKERS}-{MAX_MARKERS} pairs")

    width, height = calibration.image_size
    seen_left, seen_right = set(), set()
    points = []
    for index, (lp, rp) in enumerate(zip(left, right)):
        try:
            for pixel, seen in ((lp, seen_left), (rp, seen_right)):
                u, v = pixel
                if not (0 <= u < width and 0 <= v < height):
                    raise ValueError("Marker is outside the calibrated image")
                if pixel in seen:
                    raise ValueError("Marker is repeated in one image")
                seen.add(pixel)
            point = calibration.stereo.reconstruct(lp, rp)
            if not all(map(isfinite, point)):
                raise ValueError("Reconstruction produced a non-finite point")
            if point in points:
                raise ValueError("Reconstructed marker is repeated")
            points.append(point)
        except ValueError as exc:
            raise ValueError(f"Marker {index}: {exc}") from exc

    angle = bend_angle(points)
    source = "synthetic" if synthetic_images else calibration.source
    return Measurement(sample, source, tuple(left), tuple(right), tuple(points), angle)


def write_measurement(path, result):
    """Write the whole result before moving it to its unique export path."""
    with NamedTemporaryFile(
        mode="w", newline="", encoding="utf-8-sig", suffix=".tmp",
        dir=path.parent, delete=False,
    ) as file:
        pending = Path(file.name)
        try:
            writer = csv.writer(file)
            writer.writerow((
                "sample", "source", "marker", "ul", "vl", "ur", "vr",
                "x_mm", "y_mm", "z_mm", "bend_deg",
            ))
            for i, (left, right, xyz) in enumerate(zip(result.left, result.right, result.points)):
                values = (*left, *right, *xyz, result.bend_deg)
                writer.writerow((result.sample, result.source, i, *(f"{v:.6f}" for v in values)))
            file.close()
            pending.replace(path)
        finally:
            file.close()
            pending.unlink(missing_ok=True)
