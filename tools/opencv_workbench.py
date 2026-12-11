"""OpenCV-only review, 2D landmark tracking and masked depth export."""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry import bend_angle
from recording import DesktopVideo


def contact_sheet(video_path, output):
    video = DesktopVideo(video_path)
    tiles = []
    try:
        for index in np.linspace(0, video.count - 1, 12, dtype=int):
            decoded = video.read(int(index))
            frame = cv.imdecode(np.frombuffer(decoded.png, np.uint8), cv.IMREAD_COLOR)
            frame = preview(frame, 320, 200)
            tile = np.zeros((352, 200, 3), dtype=np.uint8)
            h, w = frame.shape[:2]
            top, left = (320-h)//2, (200-w)//2
            tile[top:top+h, left:left+w] = frame
            cv.putText(tile, f"{decoded.time_s:5.2f}s  #{index}", (9, 341),
                       cv.FONT_HERSHEY_SIMPLEX, .52, (255, 255, 255), 1, cv.LINE_AA)
            tiles.append(tile)
    finally:
        video.close()
    sheet = np.vstack([np.hstack(tiles[i:i+4]) for i in range(0, 12, 4)])
    write_image(output, sheet)


def preview(frame, max_height, max_width):
    height, width = frame.shape[:2]
    factor = min(1.0, max_height / height, max_width / width)
    size = max(1, round(width * factor)), max(1, round(height * factor))
    return cv.resize(frame, size, interpolation=cv.INTER_AREA)


def write_image(output, frame):
    ok, encoded = cv.imencode(output.suffix, frame)
    if not ok:
        raise ValueError(f"Cannot encode {output}")
    with output.open("xb") as target:
        target.write(encoded.tobytes())


def flow_step(previous, current, points):
    """Return all three tracked positions or stop on an unreliable step."""
    options = dict(winSize=(21, 21), maxLevel=3)
    start = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    moved, status, error = cv.calcOpticalFlowPyrLK(previous, current, start, None, **options)
    if moved is None or not np.all(status) or not np.isfinite(moved).all() or np.max(error) > 25:
        return None
    back, reverse_status, reverse_error = cv.calcOpticalFlowPyrLK(
        current, previous, moved, start.copy(), winSize=(21, 21), maxLevel=0,
        flags=cv.OPTFLOW_USE_INITIAL_FLOW,
    )
    if back is None or not np.all(reverse_status) or not np.isfinite(back).all() or np.max(reverse_error) > 25:
        return None
    if np.max(np.linalg.norm((back - start).reshape(-1, 2), axis=1)) > 1.5:
        return None
    moved = moved.reshape(-1, 2)
    height, width = current.shape
    if np.any(moved < 0) or np.any(moved >= (width, height)):
        return None
    if np.min(np.linalg.norm(np.diff(moved, axis=0), axis=1)) < 3:
        return None
    return moved


def review(video_path, output, start):
    video = DesktopVideo(video_path)
    window = "ActuatorLab | OpenCV 2D"
    marks = []
    camera_scale = (1.0, 1.0)
    saved = {}
    message = "Click base, middle, tip on visible features"

    def click(event, x, y, _flags, _user):
        if event == cv.EVENT_RBUTTONDOWN:
            marks.clear()
        if event == cv.EVENT_LBUTTONDOWN and len(marks) < 3:
            u, v = x / camera_scale[0], y / camera_scale[1]
            if y < image_height and all(np.linalg.norm(np.subtract((u, v), p)) >= 3 for p in marks):
                marks.append((u, v))

    def load_frame(index):
        decoded = video.read(index)
        bgr = cv.imdecode(np.frombuffer(decoded.png, np.uint8), cv.IMREAD_COLOR)
        return decoded, bgr, cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)

    def save_points(kind):
        saved[frame.index] = (frame.time_s, tuple(tuple(map(float, p)) for p in marks), kind, frame.time_source)

    try:
        if not 0 <= start < video.count:
            raise ValueError(f"Start frame must be between 0 and {video.count - 1}")
        frame, bgr, gray = load_frame(start)
        cv.namedWindow(window, cv.WINDOW_AUTOSIZE)
        cv.setMouseCallback(window, click)
        running = False
        while True:
            canvas = bgr.copy()
            positions = [tuple(round(float(v)) for v in p) for p in marks]
            for i, spot in enumerate(positions):
                cv.circle(canvas, spot, 8, (30, 235, 255), -1, cv.LINE_AA)
                cv.putText(canvas, ("base", "middle", "tip")[i], (spot[0] + 10, spot[1]),
                           cv.FONT_HERSHEY_SIMPLEX, .6, (30, 235, 255), 2, cv.LINE_AA)
                if i:
                    cv.line(canvas, positions[i-1], spot, (30, 235, 255), 3, cv.LINE_AA)
            display = preview(canvas, 620, 920)
            image_height, view_width = display.shape[:2]
            camera_scale = view_width / bgr.shape[1], image_height / bgr.shape[0]
            panel = np.full((92, max(view_width, 540), 3), 24, dtype=np.uint8)
            angle_text = f" | {bend_angle(marks):.1f} deg in projection" if len(marks) == 3 else ""
            labels = (f"2D | frame {frame.index}/{video.count-1} | {frame.time_s:.3f} s{angle_text}",
                      message, "A/D: +/- 15   Space: track/pause   M: mark   Esc: save/close")
            for y, line in zip((22, 47, 73), labels):
                cv.putText(panel, line, (9, y), cv.FONT_HERSHEY_SIMPLEX, .49,
                           (235, 235, 235), 1, cv.LINE_AA)
            screen = np.zeros((image_height + len(panel), len(panel[0]), 3), dtype=np.uint8)
            screen[:image_height, :view_width] = display
            screen[image_height:] = panel
            cv.imshow(window, screen)
            key = cv.waitKey(35 if running else 90) & 0xFF
            try:
                visible = cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) >= 1
            except cv.error:
                visible = False
            if not visible or key == 27:
                break
            if key in (ord("a"), ord("d")):
                index = max(0, min(video.count - 1, frame.index + (15 if key == ord("d") else -15)))
                frame, bgr, gray = load_frame(index)
                prior = saved.get(index)
                marks[:] = prior[1] if prior else []
                running = False
                message = "Click base, middle, tip on visible features"
            if key == ord("m") and len(marks) == 3:
                save_points("manual")
                message = "Manual points saved for this frame"
            if key == ord(" "):
                if running:
                    running = False
                    message = "Paused. Check marks before continuing"
                elif len(marks) == 3:
                    if frame.index not in saved or saved[frame.index][1] != tuple(map(tuple, marks)):
                        save_points("manual")
                    running = True
                    message = "Optical flow. Check that marks stay on the sample"
            if running and len(marks) != 3:
                running = False
                message = "Clear or re-mark all three points to resume"
            if not running:
                continue
            if frame.index + 1 == video.count:
                running = False
                message = "End of clip"
                continue
            next_frame, next_bgr, next_gray = load_frame(frame.index + 1)
            tracked = flow_step(gray, next_gray, marks)
            if tracked is None:
                running = False
                message = "Tracking lost. Move to a new frame and click again"
                continue
            frame, bgr, gray = next_frame, next_bgr, next_gray
            marks[:] = list(map(tuple, tracked))
            if frame.index not in saved or saved[frame.index][2] != "manual":
                save_points("optical_flow_review")
    finally:
        video.close()
        cv.destroyAllWindows()

    if saved:
        with output.open("x", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            writer.writerow(("frame", "video_time_s", "time_source", "landmark_source", "base_u_px", "base_v_px",
                             "mid_u_px", "mid_v_px", "tip_u_px", "tip_v_px", "projected_bend_deg"))
            for index, (time_s, points, source, time_source) in sorted(saved.items()):
                writer.writerow((index, time_s, time_source, source,
                                 *(value for point in points for value in point), bend_angle(points)))
        print(f"Saved {len(saved)} frames to {output}")
    else:
        print("No annotated frames saved")


def read_image(path):
    frame = cv.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv.IMREAD_UNCHANGED)
    if frame is None:
        raise ValueError(f"Cannot read image: {path}")
    return frame


def depth_cloud(depth_path, mask_path, calibration_path, output, color_path=None):
    """Back-project a rectified Z16 frame, keeping only valid depths in the mask."""
    depth = read_image(depth_path)
    mask = read_image(mask_path)
    calibration = json.loads(calibration_path.read_text(encoding="utf-8-sig"))
    if depth.ndim != 2 or depth.dtype != np.uint16 or mask.dtype != np.uint8 or mask.shape != depth.shape:
        raise ValueError("Use a uint16 depth PNG and a matching single-channel uint8 mask")
    if depth.shape != (calibration["height_px"], calibration["width_px"]):
        raise ValueError("Depth dimensions do not match the calibration")
    if calibration["rectified"] is not True:
        raise ValueError("A rectified depth frame is required")
    fx, fy, cx, cy, scale = (float(calibration[name]) for name in
                             ("fx_px", "fy_px", "cx_px", "cy_px", "depth_unit_mm"))
    if not np.isfinite((fx, fy, cx, cy, scale)).all() or min(fx, fy, scale) <= 0:
        raise ValueError("Calibration must have finite intrinsics and a positive depth scale")
    color = read_image(color_path) if color_path else None
    if color is not None and (color.shape != (*depth.shape, 3) or color.dtype != np.uint8):
        raise ValueError("Color must already be aligned to depth and have three uint8 channels")
    v, u = np.nonzero((depth > 0) & (mask > 0))
    if not len(u):
        raise ValueError("No valid depth inside the mask")
    z = depth[v, u] * scale
    xyz = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z))
    coverage = len(z) / np.count_nonzero(mask)
    with output.open("x", encoding="ascii", newline="\n") as file:
        file.write(f"ply\nformat ascii 1.0\ncomment camera x-right y-down z-forward in mm\nelement vertex {len(xyz)}\n")
        file.write("property float x\nproperty float y\nproperty float z\n")
        if color is not None:
            file.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        file.write("end_header\n")
        if color is None:
            np.savetxt(file, xyz, fmt="%.6f")
        else:
            np.savetxt(file, np.column_stack((xyz, color[v, u, ::-1])), fmt=("%.6f",)*3 + ("%d",)*3)
    print(f"{len(xyz)} vertices | valid depth within mask: {coverage:.1%} | {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("inspect", "track"):
        command = sub.add_parser(name)
        command.add_argument("video", type=Path)
        command.add_argument("output", type=Path)
        if name == "track":
            command.add_argument("--start", type=int, default=0)
    cloud = sub.add_parser("cloud")
    for arg in ("depth", "mask", "calibration", "output"):
        cloud.add_argument(arg, type=Path)
    cloud.add_argument("--color", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "inspect":
            contact_sheet(args.video, args.output)
        elif args.action == "track":
            review(args.video, args.output, args.start)
        else:
            depth_cloud(args.depth, args.mask, args.calibration, args.output, args.color)
    except (OSError, ValueError, KeyError, TypeError, cv.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
