"""Kivy app for stereo measurements and synthetic centerline replay."""
from math import cos, sin, radians
from pathlib import Path
from kivy.app import App
from kivy.graphics import Color, Line, Ellipse
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.widget import Widget
from kivy.uix.label import Label
from kivy.uix.button import Button
from kivy.uix.slider import Slider
from kivy.uix.spinner import Spinner
from kivy.uix.screenmanager import NoTransition, Screen, ScreenManager
from geometry import bend_angle, write_xyz
from demo import make_demo
from stereo_ui import StereoPanel
from recording_ui import BenchPanel, VideoPanel


class Preview(Widget):
    points = ()
    yaw = 35

    def __init__(self, **kw):
        super().__init__(**kw)
        self.bind(pos=self.redraw, size=self.redraw)

    def redraw(self, *_):
        self.canvas.clear()
        if not self.points or min(self.size) <= dp(40):
            return
        start = self.points[0]
        yaw = radians(self.yaw)
        coords = []
        for x,y,z in self.points:
            x,y,z = x-start[0], y-start[1], z-start[2]
            depth = -x*sin(yaw) + z*cos(yaw)
            coords.append((x*cos(yaw)+z*sin(yaw), -0.91*y+0.41*depth))
        xs, ys = zip(*coords)
        scale = min((self.width-dp(38))/max(max(xs)-min(xs),1),
                    (self.height-dp(38))/max(max(ys)-min(ys),1))
        cx, cy = (max(xs)+min(xs))/2, (max(ys)+min(ys))/2
        screen = [(self.center_x+(x-cx)*scale,self.center_y+(y-cy)*scale) for x,y in coords]
        with self.canvas:
            Color(.25,.82,.96)
            Line(points=[v for screen_point in screen for v in screen_point], width=dp(1.8))
            for x,y in screen:
                Ellipse(pos=(x-dp(4),y-dp(4)), size=(dp(8),dp(8)))


class ActuatorLab(App):
    def build(self):
        self.title = 'ActuatorLab 3D'
        root = BoxLayout(orientation='vertical')
        navigation = BoxLayout(size_hint_y=None, height=dp(44))
        screens = ScreenManager(transition=NoTransition())
        self.video = VideoPanel()
        for name, panel in (('Demo 3D', self.build_demo()),
                            ('Stereo 3D', StereoPanel(Preview)),
                            ('Video 2D', self.video),
                            ('Bench log', BenchPanel())):
            screen = Screen(name=name)
            if panel is self.video:
                screen.bind(on_pre_leave=self.video.stop)
            screen.add_widget(panel)
            screens.add_widget(screen)
            tab = Button(text=name)
            tab.bind(on_release=lambda _, target=name: setattr(screens, 'current', target))
            navigation.add_widget(tab)
        root.add_widget(navigation)
        root.add_widget(screens)
        return root

    def on_pause(self):
        self.video.stop()
        return True

    def on_stop(self):
        self.video.close()

    def build_demo(self):
        self.groups = make_demo()
        self.by_name = {key[0]: points for key,points in self.groups.items()}
        root = BoxLayout(orientation='vertical', spacing=dp(7), padding=dp(12))
        root.add_widget(Label(text='ActuatorLab 3D | Synthetic stereo demo', size_hint_y=None, height=dp(37)))
        self.preview = Preview()
        dropdown = Spinner(text=next(iter(self.by_name)), values=tuple(self.by_name),
                           size_hint_y=None, height=dp(44))
        self.info = Label(size_hint_y=None, height=dp(45))
        root.add_widget(dropdown)
        root.add_widget(self.preview)
        root.add_widget(self.info)
        slider = Slider(min=-180,max=180,value=35,size_hint_y=None,height=dp(34))
        slider.bind(value=self.rotate)
        root.add_widget(slider)
        button = Button(text='Export demo XYZ to app folder', size_hint_y=None, height=dp(48))
        self.status = Label(text='Offline | Slider rotates the measurement view', size_hint_y=None, height=dp(38))
        button.bind(on_release=self.export)
        root.add_widget(button)
        root.add_widget(self.status)
        dropdown.bind(text=lambda _, name: self.select(name))
        self.select(dropdown.text)
        return root

    def select(self,name):
        points = self.by_name[name]
        self.preview.points = points
        self.preview.redraw()
        self.info.text = f'3D bend: {bend_angle(points):.1f} deg  |  {len(points)} markers'

    def rotate(self, _, angle):
        self.preview.yaw = angle
        self.preview.redraw()

    def export(self, *_):
        try:
            path = Path(self.user_data_dir)
            path.mkdir(parents=True, exist_ok=True)
            write_xyz(path/'demo_xyz.csv',self.groups)
            self.status.text = 'Saved demo_xyz.csv (app data)'
        except OSError as err:
            self.status.text = f'Export failed: {err.strerror}'


if __name__ == '__main__':
    ActuatorLab().run()
