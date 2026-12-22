"""Check an Android CSV against the nearest desktop video timestamps."""
import argparse
from csv import DictReader
from bisect import bisect_left
from statistics import mean, median


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as src:
        rows = list(DictReader(src))
    if not rows or any(None in r or None in r.values() for r in rows):
        raise ValueError(f"Empty or malformed table: {path}")
    return rows


def compare(mobile, desktop):
    times = [float(r["video_s"]) for r in desktop]
    delta = {key: [] for key in ("body_height_px", "body_area_px2", "orientation_deg", "mean_span_px")}
    previous = -1
    for i, row in enumerate(mobile):
        t = float(row["requested_s"])
        assert int(row["sample"]) == i and t >= previous
        previous = t
        j = bisect_left(times, t)
        k = min(range(max(0, j - 1), min(len(times), j + 1)), key=lambda k: abs(times[k] - t))
        if abs(times[k] - t) > 0.1:
            raise ValueError("Check that the files describe the same video")
        assert bool(row["mean_span_px"]) == (row["four_marks"] == "1")
        assert bool(row["body_height_px"]) == (row["status"] == "body")
        for key, errors in delta.items():
            if row[key] and desktop[k][key]:
                errors.append(abs(float(row[key]) - float(desktop[k][key])))
    if not delta["body_height_px"]:
        raise ValueError("No matching body measurements")
    for key, errors in delta.items():
        if errors:
            print(f"{key}: n={len(errors)}, median absolute difference={median(errors):.3f}, "
                  f"max={max(errors):.3f}, mean absolute difference={mean(errors):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export_csv")
    parser.add_argument("geometry_csv")
    args = parser.parse_args()
    compare(read(args.export_csv), read(args.geometry_csv))
