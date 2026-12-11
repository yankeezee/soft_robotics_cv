"""Blind manual checks of the yellow outline on selected local video frames."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from yellow_outline import iou, visible_outline, working_frame


def reference_mask(shape, rings):
    result = np.zeros(shape, np.uint8)
    for index, ring in enumerate(rings):
        cv.fillPoly(result, [np.asarray(ring, np.int32)], int(index == 0))
    return result


def compare(video, destination, selected):
    cap = cv.VideoCapture(str(video))
    window = "ActuatorLab | independent contour check"
    try:
        count = round(cap.get(cv.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or count < 1:
            raise ValueError("Cannot read video")
        frames = selected or np.unique(np.linspace(0, count - 1, min(6, count), dtype=int)).tolist()
        if any(index < 0 or index >= count for index in frames):
            raise ValueError("A requested frame is outside this clip")
        if destination.exists():
            raise FileExistsError(destination)
        cv.namedWindow(window, cv.WINDOW_AUTOSIZE)
        saved = []
        for index in frames:
            cap.set(cv.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {index}")
            frame = working_frame(frame)
            h, w = frame.shape[:2]
            rings = [[]]

            def click(event, x, y, _flags, _user):
                if event == cv.EVENT_LBUTTONDOWN and 0 <= x < w and 0 <= y < h:
                    rings[-1].append((x, y))
                if event == cv.EVENT_RBUTTONDOWN and rings[-1]:
                    rings[-1].pop()

            cv.setMouseCallback(window, click)
            stop = False
            while True:
                drawing = frame.copy()
                for ring in rings:
                    if ring:
                        cv.polylines(drawing, [np.array(ring, np.int32)], True,
                                     (215, 45, 205), 1, cv.LINE_AA)
                        cv.circle(drawing, ring[-1], 2, (255, 255, 255), -1)
                screen = np.zeros((h+78, max(w, 548), 3), np.uint8)
                screen[:h, :w] = drawing
                lines = [f"#{index}  Outline only the visible sample. Click around its boundary.",
                         "Right click: undo vertex | H: add hole | R: restart | Enter: record",
                         "N: record sample absent | S: skip uncertain frame | Esc: finish"]
                for pos, line in enumerate(lines):
                    cv.putText(screen, line, (5, h+19+24*pos), cv.FONT_HERSHEY_SIMPLEX,
                               .43, (240, 240, 240), 1, cv.LINE_AA)
                cv.imshow(window, screen)
                key = cv.waitKey(60) & 255
                if key == 27 or cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) < 1:
                    stop = True
                    break
                if key == ord("r"):
                    rings = [[]]
                if key == ord("h") and len(rings[-1]) >= 3:
                    rings.append([])
                if key == ord("s"):
                    break
                if key == ord("n") or (key in (10, 13) and all(len(r) >= 3 for r in rings)):
                    absent = key == ord("n")
                    reference = reference_mask((h, w), [] if absent else rings)
                    prediction, status, _ = visible_outline(frame)
                    if prediction is None:
                        prediction = np.zeros_like(reference)
                    score = iou(reference, prediction)
                    saved.append(dict(frame=index, width=w, height=h, source_name=video.name,
                                      source_frames=count, manual_absent=absent, rings=[] if absent else rings,
                                      prediction_status=status, iou=score,
                                      presence_matches=bool(reference.any()) == bool(prediction.any())))
                    break
            if stop:
                break
        if saved:
            with destination.open("x", encoding="utf-8") as file:
                json.dump(saved, file, indent=2)
            print(f"{len(saved)} reference frames | {destination}")
    finally:
        cap.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("new_reference_json", type=Path)
    parser.add_argument("--frames", type=int, nargs="+")
    args = parser.parse_args()
    try:
        compare(args.video, args.new_reference_json, args.frames)
    except (OSError, ValueError, cv.error) as error:
        parser.exit(1, f"{error}\n")
