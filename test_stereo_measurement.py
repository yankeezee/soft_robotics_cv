import csv
from math import dist
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from stereo_measurement import (
    Calibration, SYNTHETIC_CALIBRATION, SYNTHETIC_IMAGES, measure, write_measurement,
)


# Coordinates and dimensions of the rigid target as drawn in the bundled PNGs.
LEFT = ((170, 120), (260, 180), (350, 255), (296, 324))
RIGHT = ((50, 120), (140, 180), (230, 255), (200, 324))
TRUTH = ((-100, -80, 400), (-40, -40, 400), (20, 10, 400), (-20, 70, 500))


class StereoMeasurementTests(unittest.TestCase):
    def setUp(self):
        self.calibration = Calibration.from_file(SYNTHETIC_CALIBRATION)

    def test_known_rigid_target(self):
        for path in SYNTHETIC_IMAGES:
            header = path.read_bytes()[:24]
            self.assertEqual(header[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(struct.unpack(">II", header[16:]), self.calibration.image_size)
        result = measure("rigid-1", self.calibration, LEFT, RIGHT)
        self.assertEqual(result.source, "synthetic")
        self.assertAlmostEqual(result.bend_deg, 90)
        for actual, expected in zip(result.points, TRUTH):
            self.assertLess(dist(actual, expected), 1e-9)

    def test_wrong_pair_and_camera_order(self):
        bad_right = (RIGHT[1], RIGHT[0], *RIGHT[2:])
        with self.assertRaisesRegex(ValueError, "Marker 0: Vertical mismatch"):
            measure("rigid-1", self.calibration, LEFT, bad_right)
        with self.assertRaisesRegex(ValueError, "cameras reversed"):
            measure("rigid-1", self.calibration, RIGHT, LEFT)

    def test_image_sizes_and_wrong_calibration(self):
        with self.assertRaisesRegex(ValueError, "different sizes"):
            self.calibration.check_sizes((640, 480), (640, 479))
        with self.assertRaisesRegex(ValueError, "calibration expects"):
            self.calibration.check_sizes((320, 240), (320, 240))
        bad_file = Mock()
        bad_file.read_text.return_value = (
            '{"width_px":640,"height_px":480,"focal_px":true,"cx_px":320,"cy_px":240,"baseline_mm":80}'
        )
        with self.assertRaisesRegex(ValueError, "focal_px"):
            Calibration.from_file(bad_file)

    def test_incomplete_out_of_bounds_and_repeated_markers(self):
        variants = (
            (LEFT, RIGHT[:-1], "Finish the last"),
            (LEFT[:2], RIGHT[:2], "Mark 3-6"),
            (((640, 120), *LEFT[1:]), RIGHT, "outside"),
            ((LEFT[0], *LEFT), (RIGHT[0], *RIGHT), "repeated"),
        )
        for left, right, message in variants:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                measure("rigid-1", self.calibration, left, right)
        with self.assertRaisesRegex(ValueError, "sample ID"):
            measure("  ", self.calibration, LEFT, RIGHT)

    def test_csv_preserves_id_source_order_and_coordinates(self):
        result = measure("образец, 01", self.calibration, LEFT, RIGHT)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "result.csv"
            write_measurement(path, result)
            with path.open(newline="", encoding="utf-8-sig") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual([row["marker"] for row in rows], ["0", "1", "2", "3"])
        self.assertTrue(all(row["sample"] == result.sample and row["source"] == "synthetic"
                            for row in rows))
        self.assertEqual([float(rows[0][name]) for name in ("ul", "vl", "ur", "vr")],
                         [170, 120, 50, 120])
        self.assertEqual(tuple(float(rows[-1][name]) for name in ("x_mm", "y_mm", "z_mm")), TRUTH[-1])
        self.assertEqual(float(rows[-1]["bend_deg"]), 90)
