import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from recording import BenchLog, DEMO_LOG, projected_bend, write_annotations


class RecordingTests(unittest.TestCase):
    def test_projection_and_relative_tip_csv(self):
        self.assertIsNone(projected_bend([(10, 20), (30, 20)]))
        self.assertAlmostEqual(projected_bend([(10, 20), (30, 20), (30, 40)]), 90)
        marks = {
            1: (0.1, "decoder", [(10, 20), (30, 20)]),
            2: (0.2, "decoder", [(15, 25), (35, 25)]),
            3: (0.3, "fps_estimate", [(15, 25), (42, 25)]),
            4: (0.4, "fps_estimate", [(15, 25)]),
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "video.csv"
            write_annotations(path, "local.mp4", marks)
            with path.open(newline="", encoding="utf-8-sig") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual([row["frame"] for row in rows], ["1", "1", "2", "2", "3", "3"])
        self.assertEqual([float(rows[i]["tip_delta_from_first_px"]) for i in (0, 2, 4)], [0, 0, 7])
        self.assertEqual(rows[4]["time_source"], "fps_estimate")
        self.assertEqual(rows[0]["bend_projected_deg"], "")
        self.assertFalse(any("mm" in column or "pressure" in column for column in rows[0]))

    def test_bench_log_uses_supplied_units_and_marks_missing_channels(self):
        log = BenchLog.parse(DEMO_LOG.read_text(encoding="utf-8"))
        self.assertEqual(log.source, "synthetic")
        self.assertEqual(log.rows[0].marker, "flash_start")
        self.assertEqual(log.rows[1].pressure, "5 kPa(g)")
        self.assertEqual(log.rows[-2].flow, "—")
        imported = BenchLog.parse("t_s,marker\n0,flash\n1,\n")
        self.assertEqual(imported.source, "recorded")
        self.assertEqual(imported.rows[0].pressure, "—")

    def test_bench_log_rejects_missing_units_and_nonmonotonic_times(self):
        with self.assertRaisesRegex(ValueError, "pressure needs"):
            BenchLog.parse("t_s,pressure_value\n0,1\n")
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            BenchLog.parse("t_s\n1\n1\n")
