"""Local recording review screens."""
from io import BytesIO
from math import dist
from pathlib import Path
from time import monotonic
from uuid import uuid4

from kivy.app import App
from kivy.clock import Clock
from kivy.core.image import Image as CoreImage
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.slider import Slider
from kivy.utils import platform

from recording import (
    AndroidVideo, BenchLog, DEMO_LOG, DesktopVideo, projected_bend,
    relative_tip, write_annotations,
)
from stereo_measurement import MAX_MARKERS
from stereo_ui import MarkerImage, button, choose_file, message


def android_document(mime_type, receive):
    from android import activity
    from jnius import autoclass

    Intent = autoclass("android.content.Intent")
    host = autoclass("org.kivy.android.PythonActivity").mActivity
    request = 418

    def selected(code, result, data):
        if code != request:
            return
        activity.unbind(on_activity_result=selected)
        if result == -1 and data is not None:
            uri = data.getData()
            if uri is not None:
                Clock.schedule_once(lambda _: receive(uri), 0)

    intent = Intent(Intent.ACTION_OPEN_DOCUMENT)
    intent.addCategory(Intent.CATEGORY_OPENABLE)
    intent.setType(mime_type)
    intent.putExtra(Intent.EXTRA_LOCAL_ONLY, True)
    activity.bind(on_activity_result=selected)
    try:
        host.startActivityForResult(intent, request)
    except Exception:
        activity.unbind(on_activity_result=selected)
        raise


def read_android_text(uri):
    from jnius import autoclass

    host = autoclass("org.kivy.android.PythonActivity").mActivity
    stream = host.getContentResolver().openInputStream(uri)
    if stream is None:
        raise ValueError("Cannot open this CSV")
    stream_reader = autoclass("java.io.InputStreamReader")(stream, "UTF-8")
    reader = autoclass("java.io.BufferedReader")(stream_reader)
    try:
        lines = []
        line = reader.readLine()
        while line is not None:
            lines.append(line)
            line = reader.readLine()
        return "\n".join(lines)
    finally:
        reader.close()


class VideoPanel(BoxLayout):
    def __init__(self, **kwargs):
        super().__init__(orientation="vertical", spacing=dp(5), padding=dp(10), **kwargs)
        self.reader = self.frame = None
        self.annotations = {}
        self.file_directory = Path(__file__).resolve().parent
        self.play_event = None
        self.seek_event = Clock.create_trigger(self.seek, 0.10)

        actions = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(5))
        button(actions, "Open local MP4", self.choose_video)
        self.export_button = button(actions, "Export 2D CSV", self.export)
        self.add_widget(actions)

        self.status = message(48)
        self.add_widget(self.status)
        self.view = MarkerImage(self.mark, connect=True)
        self.add_widget(self.view)

        self.frame_info = message(44)
        self.add_widget(self.frame_info)
        self.slider = Slider(min=0, max=1, step=1, size_hint_y=None, height=dp(34))
        self.slider.bind(value=self.queue_seek)
        self.add_widget(self.slider)

        controls = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(5))
        self.previous = button(controls, "Prev", lambda _: self.step(-1))
        self.play_button = button(controls, "Play", self.play)
        self.next = button(controls, "Next", lambda _: self.step(1))
        self.undo_button = button(controls, "Undo", self.undo)
        self.add_widget(controls)
        self.refresh()

    def show_error(self, exc):
        self.status.text = str(exc)

    def open_video(self, item):
        self.stop()
        reader = None
        try:
            if platform == "android":
                reader = AndroidVideo(item)
            else:
                if item.suffix.lower() != ".mp4" or not item.is_file():
                    raise ValueError("Choose a local MP4 file")
                if self.reader is not None and getattr(self.reader, "path", None) == item.resolve():
                    self.refresh()
                    return
                self.file_directory = item.parent
                reader = DesktopVideo(item)
                reader.path = item.resolve()
            frame = reader.read(0)
            texture = self.decode_texture(frame)
        except Exception as exc:
            if reader is not None:
                reader.close()
            self.show_error(exc)
            return

        self.close()
        self.reader = reader
        self.annotations = {}
        self.slider.max = max(1, reader.count - 1)
        self.show_frame(frame, texture)

    def choose_video(self, *_):
        self.stop()
        if platform == "android":
            try:
                android_document("video/mp4", self.open_video)
            except Exception as exc:
                self.show_error(exc)
        else:
            choose_file(self.file_directory, "Local video", {".mp4"}, self.open_video, self.show_error)

    @staticmethod
    def decode_texture(frame):
        return CoreImage(BytesIO(frame.png), ext="png", nocache=True).texture

    def show_frame(self, frame, texture):
        self.frame = frame
        self.view.texture = texture
        marks = self.annotations.get(frame.index)
        self.view.pixels = list(marks[2]) if marks else []
        self.slider.value = frame.index
        self.view.redraw()
        self.refresh()

    def load_frame(self, index):
        if self.frame is None or self.frame.index == index:
            return
        try:
            frame = self.reader.read(index)
            self.show_frame(frame, self.decode_texture(frame))
        except Exception as exc:
            self.stop()
            self.slider.value = self.frame.index
            self.show_error(exc)

    def queue_seek(self, _, index):
        if self.frame is not None and int(index) != self.frame.index:
            self.stop()
            self.seek_event()

    def seek(self, *_):
        if self.reader is not None:
            self.load_frame(min(self.reader.count - 1, int(self.slider.value)))

    def step(self, change):
        self.stop()
        self.load_frame(max(0, min(self.reader.count - 1, self.frame.index + change)))

    def play(self, *_):
        if self.play_event is not None:
            self.stop()
            return
        if self.frame.index == self.reader.count - 1:
            self.load_frame(0)
        start = monotonic() - self.frame.index / self.reader.fps

        def tick(_):
            index = min(self.reader.count - 1, int((monotonic() - start) * self.reader.fps))
            self.load_frame(index)
            if index == self.reader.count - 1:
                self.stop()

        self.play_button.text = "Pause"
        self.play_event = Clock.schedule_interval(tick, 0.12)

    def stop(self, *_):
        if self.play_event is not None:
            self.play_event.cancel()
            self.play_event = None
            self.play_button.text = "Play"

    def close(self, *_):
        self.stop()
        self.seek_event.cancel()
        if self.reader is not None:
            self.reader.close()
            self.reader = None

    def mark(self, point):
        if self.frame is None:
            return
        self.stop()
        if len(self.view.pixels) < MAX_MARKERS and point not in self.view.pixels:
            self.view.pixels.append(point)
            self.save_marks()

    def undo(self, *_):
        self.stop()
        if self.view.pixels:
            self.view.pixels.pop()
            self.save_marks()

    def save_marks(self):
        frame = self.frame
        if self.view.pixels:
            self.annotations[frame.index] = (frame.time_s, frame.time_source, tuple(self.view.pixels))
        else:
            self.annotations.pop(frame.index, None)
        self.view.redraw()
        self.refresh()

    def refresh(self):
        frame = self.frame
        points = self.view.pixels
        complete = [index for index, item in self.annotations.items() if len(item[2]) >= 2]
        self.export_button.disabled = not complete
        self.slider.disabled = self.play_button.disabled = frame is None or self.reader.count < 2
        self.previous.disabled = frame is None or frame.index == 0
        self.next.disabled = frame is None or frame.index >= self.reader.count - 1
        self.undo_button.disabled = not points
        if frame is None:
            self.status.text = "Open one recording for 2D frame review."
            self.frame_info.text = ""
            return
        self.status.text = "Projection only | Pixels and degrees\nTap base, any intermediate markers, then tip."
        angle = projected_bend(points)
        metrics = f"{len(points)} markers"
        if angle is not None:
            metrics += f" | {angle:.1f}° projected"
        if len(points) >= 2:
            reference = relative_tip(self.annotations[min(complete)][2])
            metrics += f" | tip change {dist(relative_tip(points), reference):.1f} px"
        estimated = " ~" if frame.time_source == "fps_estimate" else " "
        self.frame_info.text = f"Frame {frame.index + 1}/{self.reader.count} |{estimated}{frame.time_s:.3f} s\n{metrics}"

    def export(self, *_):
        self.stop()
        try:
            path = Path(App.get_running_app().user_data_dir) / f"video2d_{uuid4().hex[:12]}.csv"
            write_annotations(path, self.reader.name, self.annotations)
            self.status.text = f"Saved {path.name}\nApp data folder"
        except (OSError, ValueError) as exc:
            self.show_error(exc)


class BenchPanel(BoxLayout):
    def __init__(self, **kwargs):
        super().__init__(orientation="vertical", padding=dp(10), spacing=dp(8), **kwargs)
        self.log = None
        self.file_directory = DEMO_LOG.parent
        actions = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(5))
        button(actions, "Synthetic log", lambda _: self.load_log(DEMO_LOG))
        button(actions, "Open CSV", self.choose_log)
        self.add_widget(actions)
        self.status = message(68)
        self.status.text = "Open a bench CSV or the synthetic example."
        self.add_widget(self.status)
        self.readout = message(130)
        self.add_widget(self.readout)
        self.slider = Slider(min=0, max=1, step=1, disabled=True, size_hint_y=None, height=dp(44))
        self.slider.bind(value=self.refresh)
        self.add_widget(self.slider)
        self.add_widget(BoxLayout())

    def show_error(self, exc):
        self.status.text = str(exc)

    def load_log(self, item):
        try:
            if isinstance(item, Path):
                self.file_directory = item.parent
                text = item.read_text(encoding="utf-8-sig")
            else:
                text = read_android_text(item)
            log = BenchLog.parse(text)
        except Exception as exc:
            self.show_error(exc)
            return
        self.log = log
        self.slider.value = 0
        self.slider.max = max(1, len(log.rows) - 1)
        self.slider.disabled = len(log.rows) < 2
        self.refresh()

    def choose_log(self, *_):
        if platform == "android":
            try:
                android_document("text/*", self.load_log)
            except Exception as exc:
                self.show_error(exc)
        else:
            choose_file(self.file_directory, "Bench CSV", {".csv"}, self.load_log, self.show_error)

    def refresh(self, *_):
        source = "SYNTHETIC demo" if self.log.source == "synthetic" else "Imported bench log"
        self.status.text = f"{source}\nBench time only | Video alignment pending"
        index = int(self.slider.value)
        row = self.log.rows[index]
        self.readout.text = (
            f"Sample {index + 1}/{len(self.log.rows)} | {row.time_s:g} s\n"
            f"Pressure: {row.pressure}\nFlow: {row.flow}\nMarker: {row.marker or '—'}"
        )
