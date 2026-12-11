"""Offline video frame access and the bench log interchange format."""
import csv
from dataclasses import dataclass
from io import StringIO
from math import dist, isfinite
from pathlib import Path

from geometry import bend_angle


DEMO_LOG = Path(__file__).resolve().parent / "synthetic_target" / "bench_demo.csv"


@dataclass(frozen=True)
class VideoFrame:
    index: int
    time_s: float
    time_source: str
    png: bytes


class DesktopVideo:
    def __init__(self, path):
        try:
            import cv2
        except ImportError as exc:
            raise ValueError("Video needs OpenCV in this Python environment") from exc
        self.cv2 = cv2
        self.name = path.name
        self.capture = cv2.VideoCapture(str(path))
        frames = self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        if not self.capture.isOpened() or not all(isfinite(n) and n > 0 for n in (frames, self.fps)):
            self.close()
            raise ValueError("Cannot read this video or its frame timeline")
        self.count = int(frames)

    def read(self, index):
        cv2 = self.cv2
        if int(self.capture.get(cv2.CAP_PROP_POS_FRAMES)) != index:
            if not self.capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise ValueError(f"Cannot seek to frame {index}")
        ok, frame = self.capture.read()
        if not ok:
            raise ValueError(f"Cannot decode frame {index}")
        time_s = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
        source = "decoder"
        if not isfinite(time_s) or time_s < 0 or (index > 0 and time_s == 0):
            time_s, source = index / self.fps, "fps_estimate"
        ok, png = cv2.imencode(".png", frame)
        if not ok:
            raise ValueError(f"Cannot display frame {index}")
        return VideoFrame(index, time_s, source, png.tobytes())

    def close(self):
        self.capture.release()


class AndroidVideo:
    """Frame review through Android's built-in decoder (API 28 or newer)."""

    def __init__(self, uri):
        from jnius import autoclass

        retriever = autoclass("android.media.MediaMetadataRetriever")
        self.decoder = retriever()
        try:
            host = autoclass("org.kivy.android.PythonActivity").mActivity
            self.decoder.setDataSource(host, uri)
            duration_s = int(self.decoder.extractMetadata(retriever.METADATA_KEY_DURATION)) / 1000
            self.count = int(self.decoder.extractMetadata(retriever.METADATA_KEY_VIDEO_FRAME_COUNT))
            if self.count < 1 or duration_s <= 0:
                raise ValueError("Cannot read Android video frame count or duration")
            self.fps = self.count / duration_s
            self.buffers = autoclass("java.io.ByteArrayOutputStream")
            self.png = autoclass("android.graphics.Bitmap$CompressFormat").PNG
            self.name = uri.getLastPathSegment().rsplit("/", 1)[-1]
        except Exception:
            self.close()
            raise

    def read(self, index):
        bitmap = self.decoder.getFrameAtIndex(index)
        if bitmap is None:
            raise ValueError(f"Cannot decode frame {index}")
        try:
            buffer = self.buffers()
            if not bitmap.compress(self.png, 100, buffer):
                raise ValueError(f"Cannot display frame {index}")
            png = bytes(value & 255 for value in buffer.toByteArray())
        finally:
            bitmap.recycle()
        return VideoFrame(index, index / self.fps, "fps_estimate", png)

    def close(self):
        self.decoder.release()


def projected_bend(points):
    if len(points) < 3:
        return None
    return bend_angle(points)


def relative_tip(points):
    """Tip position relative to the base, in the image coordinate system."""
    (x0, y0), (x1, y1) = points[0], points[-1]
    return x1 - x0, y1 - y0


def write_annotations(path, recording_name, annotations):
    """Save video time and 2D results for annotated frames only."""
    complete = sorted((index, item) for index, item in annotations.items() if len(item[2]) >= 2)
    if not complete:
        raise ValueError("Mark the base and tip on at least one frame")
    reference = relative_tip(complete[0][1][2])
    with path.open("x", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow((
            "recording", "frame", "video_time_s", "time_source", "marker",
            "u_px", "v_px", "bend_projected_deg", "tip_delta_from_first_px",
        ))
        for index, (time_s, time_source, points) in complete:
            angle = projected_bend(points)
            delta = dist(relative_tip(points), reference)
            for marker, (u, v) in enumerate(points):
                writer.writerow((
                    recording_name, index, f"{time_s:.6f}", time_source, marker,
                    f"{u:.3f}", f"{v:.3f}", "" if angle is None else f"{angle:.3f}", f"{delta:.3f}",
                ))


@dataclass(frozen=True)
class BenchRow:
    time_s: float
    pressure: str
    flow: str
    marker: str


@dataclass(frozen=True)
class BenchLog:
    source: str
    rows: tuple[BenchRow, ...]

    @classmethod
    def parse(cls, text):
        reader = csv.DictReader(StringIO(text.lstrip("\ufeff"), newline=""))
        if not reader.fieldnames or "t_s" not in reader.fieldnames:
            raise ValueError("Bench CSV needs a t_s column")
        rows = []
        sources = set()
        for line, row in enumerate(reader, 2):
            try:
                time_s = float(row["t_s"])
                if not isfinite(time_s) or (rows and time_s <= rows[-1].time_s):
                    raise ValueError("t_s must be finite and strictly increasing")
                source = (row.get("source") or "recorded").strip().lower()
                if source not in ("synthetic", "recorded"):
                    raise ValueError("source must be synthetic or recorded")
                sources.add(source)
                rows.append(BenchRow(time_s, read_channel(row, "pressure"), read_channel(row, "flow"),
                                     (row.get("marker") or "").strip()))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Bench CSV line {line}: {exc}") from exc
        if not rows:
            raise ValueError("Bench CSV has no samples")
        if len(sources) != 1:
            raise ValueError("Bench CSV must use one source throughout")
        return cls(sources.pop(), tuple(rows))


def read_channel(row, name):
    value = (row.get(f"{name}_value") or "").strip()
    if not value:
        return "—"
    unit = (row.get(f"{name}_unit") or "").strip()
    if not unit or not isfinite(float(value)):
        raise ValueError(f"{name} needs a finite value and a unit")
    return f"{value} {unit}"
