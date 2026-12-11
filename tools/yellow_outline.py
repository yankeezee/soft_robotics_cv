"""Outline the visible pale yellow actuator in a local recording using OpenCV."""
import argparse
import csv
from collections import Counter
import math
from pathlib import Path

import cv2 as cv
import numpy as np


def ellipse(radius):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def visible_outline(bgr):
    """Segment this recording's pale yellow sample at the supplied working resolution."""
    hsv = cv.cvtColor(bgr, cv.COLOR_BGR2HSV)
    height, width = hsv.shape[:2]
    radius = max(1, round(min(height, width) / 360))
    strict = cv.inRange(hsv, (18, 40, 45), (34, 255, 255))
    loose = cv.inRange(hsv, (14, 19, 35), (40, 255, 255))
    loose = cv.morphologyEx(loose, cv.MORPH_OPEN, ellipse(radius))
    loose = cv.morphologyEx(loose, cv.MORPH_CLOSE, ellipse(3 * radius))
    strong_regions = cv.morphologyEx(strict, cv.MORPH_CLOSE, ellipse(2 * radius))
    count, labels = cv.connectedComponents(strong_regions)
    votes = np.bincount(labels[strict != 0], minlength=count)
    votes[0] = 0
    best = int(votes.argmax())
    if votes[best] < max(25, width * height * 0.001):
        return None, "missing", None
    if np.count_nonzero(votes >= votes[best] * 0.5) > 1:
        return None, "ambiguous", None
    anchor = np.uint8(labels == best)
    # Allow pale edges near the strong component. Low-saturation background can
    # share the same hue and connect to the sample over a large part of a frame.
    nearby = cv.dilate(anchor, ellipse(10 * radius))
    support = (nearby & (loose > 0)).astype(np.uint8)
    core = ((strict > 0) & (anchor > 0) & (support > 0)).astype(np.uint8)
    if not np.any(core):
        return None, "weak_seeds", None
    agreement = np.count_nonzero(core) / np.count_nonzero(support)
    x, y, w, h = cv.boundingRect(support)
    pad = 8 * radius
    roi = np.s_[max(0, y-pad):min(height, y+h+pad), max(0, x-pad):min(width, x+w+pad)]
    support_roi = support[roi]
    allowed = cv.dilate(support_roi, ellipse(3 * radius))
    seeds = cv.erode(core[roi], ellipse(radius))
    if not seeds.any() or allowed.all():
        return None, "weak_seeds", agreement
    trimap = np.full(support_roi.shape, cv.GC_BGD, np.uint8)
    trimap[allowed != 0] = cv.GC_PR_BGD
    trimap[support_roi != 0] = cv.GC_PR_FGD
    trimap[seeds != 0] = cv.GC_FGD
    cv.setRNGSeed(21)
    cv.grabCut(bgr[roi], trimap, None, np.zeros((1, 65)), np.zeros((1, 65)),
               1, cv.GC_INIT_WITH_MASK)
    foreground = (trimap & 1).astype(np.uint8)
    count, components = cv.connectedComponents(foreground)
    support_votes = np.bincount(components[seeds != 0], minlength=count)
    support_votes[0] = 0
    mask = np.zeros_like(support)
    mask[roi] = components == support_votes.argmax()
    return mask, "candidate", agreement


def working_frame(frame):
    h, w = frame.shape[:2]
    scale = min(1.0, 360 / min(h, w))
    return cv.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv.INTER_AREA)


def border_sides(mask):
    return [side for side, edge in (("left", mask[:, 0]), ("right", mask[:, -1]),
                                     ("top", mask[0]), ("bottom", mask[-1])) if edge.any()]


def iou(first, second):
    union = np.count_nonzero(first | second)
    return np.count_nonzero(first & second) / union if union else None


def overlay(frame, mask, label):
    result = frame.copy()
    if mask is not None:
        tinted = cv.addWeighted(result, .84, np.full_like(result, (0, 185, 255)), .16, 0)
        np.copyto(result, tinted, where=mask[:, :, None].astype(bool))
        contours, _ = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
        cv.drawContours(result, contours, -1, (0, 65, 245), 2, cv.LINE_AA)
    cv.rectangle(result, (0, 0), (result.shape[1], 29), (24, 24, 24), -1)
    cv.putText(result, label, (5, 20), cv.FONT_HERSHEY_SIMPLEX, .43, (240, 240, 240), 1, cv.LINE_AA)
    return result


def segment(video, output):
    cap = cv.VideoCapture(str(video))
    writer = None
    try:
        ok, original = cap.read()
        if not ok:
            raise ValueError("Cannot decode the first frame")
        fps = cap.get(cv.CAP_PROP_FPS)
        expected = round(cap.get(cv.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0 or expected <= 0:
            raise ValueError("Valid video FPS and frame count are required")
        frame = working_frame(original)
        h, w = frame.shape[:2]
        native_h, native_w = original.shape[:2]
        if h % 2 or w % 2:
            raise ValueError("MJPEG preview requires even working dimensions")
        output.mkdir(exist_ok=False)
        writer = cv.VideoWriter(str(output / "outline.avi"), cv.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
        if not writer.isOpened():
            raise ValueError("Could not open the local MJPEG encoder")
        panels = []
        sample_indices = set(np.linspace(0, expected - 1, min(6, expected), dtype=int))
        counts = Counter()
        index = 0
        previous = previous_gray = None
        flow_estimator = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
        yy, xx = np.indices((h, w), dtype=np.float32)
        with (output / "outline.csv").open("x", encoding="utf-8-sig", newline="") as stream:
            table = csv.writer(stream)
            table.writerow(("frame", "nominal_time_s", "status", "border", "color_core_fraction",
                            "motion_warp_iou", "visible_area_source_px2_est", "visible_center_u_source_px",
                            "visible_center_v_source_px"))
            while ok:
                frame = working_frame(original)
                gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                mask, status, agreement = visible_outline(frame)
                sides = []
                overlap = area = u = v = None
                if mask is not None:
                    sides = border_sides(mask)
                    status = "at_border" if sides else "in_frame"
                    if previous is not None:
                        # Current-to-previous motion from the image, independently of the color mask.
                        flow = flow_estimator.calc(gray, previous_gray, None)
                        warped = cv.remap(previous, xx + flow[:, :, 0], yy + flow[:, :, 1], cv.INTER_NEAREST)
                        overlap = iou(mask, warped)
                    moments = cv.moments(mask, binaryImage=True)
                    area = round(moments["m00"] * native_w * native_h / (w * h), 1)
                    u = round((moments["m10"] / moments["m00"] + .5) * native_w / w - .5, 2)
                    v = round((moments["m01"] / moments["m00"] + .5) * native_h / h - .5, 2)
                previous, previous_gray = mask, gray
                counts[status] += 1
                table.writerow((index, round(index / fps, 6), status, "+".join(sides),
                                None if agreement is None else round(agreement, 4),
                                None if overlap is None else round(overlap, 4), area, u, v))
                result = overlay(frame, mask, f"#{index}   {index/fps:.2f} s   {status} {'+'.join(sides)}")
                writer.write(result)
                if index in sample_indices:
                    scale = min(1, 330 / h, 260 / w)
                    size = (max(1, round(w * scale)), max(1, round(h * scale)))
                    panels.append(np.hstack([cv.resize(view, size, interpolation=cv.INTER_AREA)
                                             for view in (frame, result)]))
                index += 1
                ok, original = cap.read()
        if panels:
            if len(panels) % 2:
                panels.append(np.zeros_like(panels[0]))
            sheet = np.vstack([np.hstack(panels[j:j+2]) for j in range(0, len(panels), 2)])
            if not cv.imwrite(str(output / "original-and-outline.png"), sheet):
                raise OSError("Could not write contact sheet")
        if index != expected:
            raise ValueError(f"Decoded {index} of {expected} frames. Outputs are incomplete.")
        print(f"{index} frames, {native_w}x{native_h} source, {w}x{h} analysis and preview. {dict(counts)}")
    finally:
        if writer is not None:
            writer.release()
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("new_output_dir", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(2)
    try:
        segment(args.video, args.new_output_dir)
    except (OSError, ValueError, cv.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
