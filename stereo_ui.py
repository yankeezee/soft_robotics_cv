"""Kivy workflow for a pair of already rectified image files."""
from pathlib import Path
from uuid import uuid4

from kivy.core.image import Image as CoreImage
from kivy.core.text import Label as CoreLabel
from kivy.graphics import Color, Line, Rectangle
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.filechooser import FileChooserListView
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.slider import Slider
from kivy.uix.textinput import TextInput
from kivy.uix.widget import Widget

from stereo_measurement import (
    Calibration, MAX_MARKERS, MIN_MARKERS, SYNTHETIC_CALIBRATION, SYNTHETIC_IMAGES,
    measure, write_measurement,
)


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def message(height):
    label = Label(halign="center", valign="middle", size_hint_y=None, height=dp(height))
    label.bind(width=lambda widget, width: setattr(widget, "text_size", (width, None)))
    return label


def button(row, title, callback):
    button = Button(text=title)
    button.bind(on_release=callback)
    row.add_widget(button)
    return button


def choose_file(directory, title, extensions, load, on_error):
    content = BoxLayout(orientation="vertical", spacing=dp(5))
    picker = FileChooserListView(
        path=str(directory),
        filters=[lambda _, name: Path(name).suffix.lower() in extensions],
    )
    content.add_widget(picker)
    controls = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(5))
    popup = Popup(title=title, content=content, size_hint=(0.94, 0.9))

    def accept(*_):
        path = Path(picker.selection[0])
        popup.dismiss()
        try:
            load(path)
        except (OSError, ValueError) as exc:
            on_error(exc)

    button(controls, "Cancel", lambda *_: popup.dismiss())
    open_button = button(controls, "Open", accept)
    open_button.disabled = True
    picker.bind(selection=lambda _, files: setattr(open_button, "disabled", not files))
    content.add_widget(controls)
    popup.open()


def read_image(path):
    if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
        raise ValueError("Choose a PNG or JPEG file")
    try:
        return CoreImage(str(path), nocache=True).texture
    except Exception as exc:
        # Kivy's image providers can raise a plain Exception for a corrupt file.
        raise ValueError(f"Cannot decode {path.name}") from exc


class MarkerImage(Widget):
    def __init__(self, mark, *, connect=False, **kwargs):
        super().__init__(**kwargs)
        self.mark = mark
        self.connect = connect
        self.texture = None
        self.pixels = []
        self.bind(pos=self.redraw, size=self.redraw)

    def image_bounds(self):
        width, height = self.texture.size
        scale = min(self.width / width, self.height / height)
        return self.center_x - width * scale / 2, self.center_y - height * scale / 2, scale

    def redraw(self, *_):
        self.canvas.clear()
        if self.texture is None or min(self.size) <= 0:
            return
        x, y, scale = self.image_bounds()
        width, height = self.texture.size
        positions = [
            (x + (u + 0.5) * scale, y + (height - v - 0.5) * scale)
            for u, v in self.pixels
        ]
        with self.canvas:
            Color(1, 1, 1)
            Rectangle(texture=self.texture, pos=(x, y), size=(width * scale, height * scale))
            if self.connect and len(positions) > 1:
                Color(1, 0.73, 0.18)
                Line(points=[value for position in positions for value in position], width=dp(1.25))
            for index, (px, py) in enumerate(positions):
                Color(1, 0.73, 0.18)
                Line(circle=(px, py, dp(7)), width=dp(1.25))
                label = CoreLabel(text=str(index), font_size=dp(14), bold=True)
                label.refresh()
                Color(1, 1, 1)
                Rectangle(texture=label.texture, pos=(px - dp(16), py + dp(3)),
                          size=label.texture.size)

    def on_touch_down(self, touch):
        if self.texture is None or not self.collide_point(*touch.pos):
            return super().on_touch_down(touch)
        if "button" in touch.profile and touch.button != "left":
            return super().on_touch_down(touch)
        x, y, scale = self.image_bounds()
        if scale <= 0:
            return False
        width, height = self.texture.size
        u = (touch.x - x) / scale
        row_from_bottom = (touch.y - y) / scale
        if not (0 <= u < width and 0 <= row_from_bottom < height):
            return False
        self.mark((min(width - 1, max(0, u - 0.5)),
                   min(height - 1, max(0, height - row_from_bottom - 0.5))))
        return True


class StereoPanel(BoxLayout):
    def __init__(self, preview_factory, **kwargs):
        super().__init__(orientation="vertical", spacing=dp(6), padding=dp(10), **kwargs)
        self.preview_factory = preview_factory
        self.directory = SYNTHETIC_CALIBRATION.parent.parent
        self.image_paths = [None, None]
        self.calibration_path = None
        self.calibration = None

        sources = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(5))
        self.source_buttons = []
        for side, title in enumerate(("Left image", "Right image")):
            control = button(sources, title, lambda _, i=side: self.choose_image(i))
            self.source_buttons.append(control)
        self.calibration_button = button(sources, "Calibration", self.choose_calibration)
        for control in (*self.source_buttons, self.calibration_button):
            control.shorten = True
            control.bind(size=lambda widget, size: setattr(widget, "text_size", (size[0] - dp(8), None)))
        self.add_widget(sources)

        setup = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(5))
        self.sample = TextInput(hint_text="Sample ID", multiline=False, write_tab=False)
        setup.add_widget(self.sample)
        button(setup, "Synthetic target", self.load_synthetic)
        self.add_widget(setup)

        self.status = message(46)
        self.add_widget(self.status)
        images = BoxLayout(spacing=dp(6))
        images.bind(size=self.layout_images)
        self.views = [MarkerImage(lambda pixel, i=side: self.add_marker(i, pixel)) for side in range(2)]
        for title, view in zip(("Left", "Right"), self.views):
            column = BoxLayout(orientation="vertical")
            label = message(23)
            label.text = title
            column.add_widget(label)
            column.add_widget(view)
            images.add_widget(column)
        self.add_widget(images)

        controls = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(5))
        self.undo_button = button(controls, "Undo", self.undo)
        self.clear_button = button(controls, "Clear", self.clear)
        self.reconstruct_button = button(controls, "Reconstruct", self.reconstruct)
        self.add_widget(controls)
        self.refresh()

    @staticmethod
    def layout_images(images, size):
        width, height = size
        images.orientation = "horizontal" if width >= 1.4 * height else "vertical"

    def select_file(self, title, extensions, load):
        def selected(path):
            self.directory = path.parent
            load(path)

        choose_file(self.directory, title, extensions, selected,
                    lambda exc: setattr(self.status, "text", str(exc)))

    def choose_image(self, side):
        title = ("Left image", "Right image")[side]
        self.select_file(title, IMAGE_EXTENSIONS, lambda path: self.load_image(side, path))

    def choose_calibration(self, *_):
        self.select_file("Rectified calibration", {".json"}, self.load_calibration)

    def load_image(self, side, path):
        texture = read_image(path)
        self.views[side].texture = texture
        self.image_paths[side] = path.resolve()
        self.clear()

    def load_calibration(self, path):
        self.calibration = Calibration.from_file(path)
        self.calibration_path = path
        self.clear()

    def load_synthetic(self, *_):
        try:
            calibration = Calibration.from_file(SYNTHETIC_CALIBRATION)
            textures = [read_image(path) for path in SYNTHETIC_IMAGES]
            calibration.check_sizes(*(texture.size for texture in textures))
        except (OSError, ValueError) as exc:
            self.status.text = str(exc)
            return
        self.calibration = calibration
        self.calibration_path = SYNTHETIC_CALIBRATION
        self.image_paths = list(SYNTHETIC_IMAGES)
        for view, texture in zip(self.views, textures):
            view.texture = texture
        self.sample.text = "synthetic-rigid-01"
        self.clear()

    def pair_problem(self):
        left, right = self.image_paths
        if left is None or right is None or self.calibration is None:
            return "Open the left image, right image and calibration to start."
        if left == right:
            return "Choose a different file for each camera."
        try:
            self.calibration.check_sizes(*(view.texture.size for view in self.views))
        except ValueError as exc:
            return str(exc)
        return None

    def has_synthetic_images(self):
        return any(path in SYNTHETIC_IMAGES for path in self.image_paths)

    def refresh(self, error=None):
        for name, button, path in zip(("Left", "Right"), self.source_buttons, self.image_paths):
            button.text = f"{name}: {path.name}" if path else f"{name} image"
        path = self.calibration_path
        self.calibration_button.text = f"Cal: {path.name}" if path else "Calibration"
        left, right = (view.pixels for view in self.views)
        problem = self.pair_problem()
        self.undo_button.disabled = self.clear_button.disabled = not left
        self.reconstruct_button.disabled = bool(problem) or len(left) != len(right) or len(left) < MIN_MARKERS
        if error or problem:
            self.status.text = error or problem
            return
        synthetic = self.has_synthetic_images() or self.calibration.source == "synthetic"
        source = "SYNTHETIC | Known angle: 90°" if synthetic and (
            tuple(self.image_paths) == SYNTHETIC_IMAGES and path == SYNTHETIC_CALIBRATION
        ) else ("SYNTHETIC" if synthetic else "Imported pair")
        if len(right) == MAX_MARKERS:
            step = "6 pairs marked. Reconstruct or undo."
        else:
            side = "left" if len(left) == len(right) else "right"
            step = f"Marker {len(right)}: tap {side} (base to tip)."
        self.status.text = f"{source}\n{step}"

    def add_marker(self, side, pixel):
        if self.pair_problem() is not None:
            self.refresh()
            return
        left, right = (view.pixels for view in self.views)
        expected = int(len(left) != len(right))
        if side != expected or len(right) == MAX_MARKERS:
            self.refresh()
            return
        view = self.views[side]
        if pixel in view.pixels:
            self.refresh("Choose a different marker in this image.")
            return
        if side == 1:
            try:
                self.calibration.stereo.reconstruct(left[-1], pixel)
            except ValueError as exc:
                self.refresh(f"Marker {len(right)}: {exc}")
                return
        view.pixels.append(pixel)
        view.redraw()
        self.refresh()

    def undo(self, *_):
        left, right = self.views
        view = right if len(left.pixels) == len(right.pixels) else left
        if view.pixels:
            view.pixels.pop()
            view.redraw()
        self.refresh()

    def clear(self, *_):
        for view in self.views:
            view.pixels.clear()
            view.redraw()
        self.refresh()

    def reconstruct(self, *_):
        problem = self.pair_problem()
        if problem:
            self.refresh(problem)
            return
        try:
            result = measure(
                self.sample.text, self.calibration, *(view.pixels for view in self.views),
                synthetic_images=self.has_synthetic_images(),
            )
        except ValueError as exc:
            self.refresh(str(exc))
            return
        self.show_result(result)

    def show_result(self, result):
        content = BoxLayout(orientation="vertical", spacing=dp(6), padding=dp(6))
        info = message(50)
        source = "SYNTHETIC" if result.source == "synthetic" else "Imported pair"
        info.text = f"{source}\n3D bend: {result.bend_deg:.1f}° | {len(result.points)} markers"
        content.add_widget(info)
        preview = self.preview_factory()
        preview.points = result.points
        content.add_widget(preview)
        slider = Slider(min=-180, max=180, value=35, size_hint_y=None, height=dp(36))

        def rotate(_, angle):
            preview.yaw = angle
            preview.redraw()

        slider.bind(value=rotate)
        content.add_widget(slider)
        status = message(55)
        status.text = "Export location: app data folder"
        content.add_widget(status)

        controls = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(5))
        popup = Popup(title=f"Sample: {result.sample}", content=content, size_hint=(0.94, 0.92))

        def export(*_):
            from kivy.app import App

            try:
                dir_path = Path(App.get_running_app().user_data_dir)
                path = dir_path / f"stereo_{uuid4().hex[:12]}.csv"
                write_measurement(path, result)
                status.text = f"Saved {path.name}\n{dir_path}"
            except OSError as exc:
                status.text = f"Export failed: {exc}"

        button(controls, "Back", lambda *_: popup.dismiss())
        button(controls, "Export CSV", export)
        content.add_widget(controls)
        popup.open()
