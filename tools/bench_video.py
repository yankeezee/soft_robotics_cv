"""Render synchronized bench recordings and a real-time highlights reel from a bench export."""
import argparse
import csv
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bench_clock import bench_samples, relay_times
from bench_deformation import find_anchor
from bench_shape import body_centerline, draw_centerline, end_face, metrics, resize
import av  # bench_deformation also adds the project's local PyAV directory

TIME_BASE = Fraction(1, 90000)
WIDTH, HEIGHT = 1280, 720
HISTORY = 6
SCALE = 105
PLOT_WIDTH = HISTORY * SCALE
PLOT_X = 604
PLOT_HEIGHT = 105
PHOTO = (30, 94, 478, 548)
# Source-specific framing keeps the attachment and the complete trajectory visible.
# Highlight windows are (cycle number, seconds of context before ON, seconds after OFF).
SPECIMENS = {
    'TC_00001': ('Lateral bending', (48, 101, 286), [(2, 1.15, 2.3)]),
    'TC_00002 (2)': ('Marker displacement', (4, 60, 236), [(1, 1.1, 3.2)]),
    'TC_00003': ('S-shaped bending', (-5, 192, 430),
                 [(3, 1.1, 1.7), (4, 1.1, 2.2), (9, 1.1, 2.2)]),
    'TC_00005': ('Surface folding', (0, 88, 265), [(2, 1.1, 4.9), (7, 1.1, 2.4)]),
}

def bgr(color):
    return tuple(bytes.fromhex(color)[::-1])

BG = bgr('0B1C2A')
PANEL = bgr('112837')
WHITE = bgr('F2F7F9')
FADED = bgr('ABC1CE')
GRID = bgr('2B4251')
BAND = bgr('183C47')
TEAL = bgr('55DCC3')
SKY = bgr('72BCFF')
AMBER = bgr('FFB859')
PINK = bgr('FF7D87')
MARK = bgr('FFB421')
AXIS = (255, 195, 70)
AA = cv.LINE_AA

@lru_cache(maxsize=24)
def font(size, weight):
    return ImageFont.truetype('C:/Windows/Fonts/' + weight + '.ttf', size)

@lru_cache(maxsize=800)
def glyphs(text, size, weight):
    face = font(size, weight)
    left, top, right, bottom = face.getbbox(text, anchor='ls')
    layer = Image.new('L', (right-left, bottom-top))
    ImageDraw.Draw(layer).text((-left, -top), text, font=face, anchor='ls', fill=255)
    return np.asarray(layer), top

def label(frame, text, x, baseline, size, color=WHITE, weight='seguisb', right=False):
    alpha, yoff = glyphs(text, size, weight)
    h, w = alpha.shape
    if right:
        x -= w
    y = baseline+yoff
    patch = frame[y:y+h, x:x+w]
    if patch.shape[:2] != (h,w):
        raise ValueError(f'Text outside frame: {text}')
    # Blend glyphs in BGR without converting the video frame to a PIL canvas.
    layer = np.empty_like(patch)
    layer[:] = color
    opacity = alpha[:, :, None].astype(np.float32) / 255
    patch[:] = patch + (layer.astype(np.float32) - patch) * opacity

def table(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def series(rows, key):
    return np.array([float(r[key]) if r[key] else np.nan for r in rows])

def clock_text(t):
    ticks = round(t*100)
    return f'{ticks//6000:02d}:{ticks//100%60:02d}.{ticks%100:02d}'

def number(value, digits):
    return f'{value:.{digits}f}'.replace('-', '−') if np.isfinite(value) else '—'

class Plot:
    """Pre-rasterize a complete trace. A moving viewport reveals elapsed time only."""
    def __init__(self, times, values, domain, color, start, stop, pulses, kind):
        self.low, self.high = domain
        self.color = color
        self.start = start
        self.values = values
        self.times = times
        self.kind = kind
        self.strip = np.full((PLOT_HEIGHT+1, self.x(stop)+5, 3), PANEL, np.uint8)
        for on, off in pulses:
            x1, x2 = self.x(on), self.x(off)
            if x2 >= PLOT_WIDTH and x1 < self.strip.shape[1]:
                self.strip[:, max(PLOT_WIDTH,x1):x2] = BAND
        for level in (self.low, (self.low+self.high)/2, self.high):
            y = self.y(level)
            cv.line(self.strip, (0,y), (self.strip.shape[1]-1,y), GRID, 1)
        if self.low < 0 < self.high:
            y = self.y(0)
            cv.line(self.strip, (0,y), (self.strip.shape[1]-1,y), bgr('466171'), 1)
        for on,off in pulses:
            for t in (on,off):
                if start <= t <= stop:
                    x = self.x(t)
                    for y in range(0,PLOT_HEIGHT,8):
                        cv.line(self.strip,(x,y),(x,y+3),bgr('588A91'),1)
        self.draw_samples()

    def x(self, t):
        return PLOT_WIDTH + round((t-self.start)*SCALE)

    def y(self, value):
        return round(PLOT_HEIGHT*(self.high-value)/(self.high-self.low))

    def draw_samples(self):
        previous = None
        for i,(t,v) in enumerate(zip(self.times,self.values)):
            x = self.x(t)
            if not np.isfinite(v):
                if self.kind=='flow':
                    cv.line(self.strip,(x-5,6),(x+5,16),PINK,2,AA)
                    cv.line(self.strip,(x+5,6),(x-5,16),PINK,2,AA)
                previous = None
                continue
            y = self.y(v)
            if self.kind=='flow':
                cv.line(self.strip,(x,self.y(0)),(x,y),self.color,2,AA)
                cv.circle(self.strip,(x,y),4,self.color,-1,AA)
            elif self.kind=='pressure':
                if previous is not None and t-self.times[i-1]<.16:
                    cv.line(self.strip,previous,(x,previous[1]),self.color,2,AA)
                    cv.line(self.strip,(x,previous[1]),(x,y),self.color,2,AA)
                cv.circle(self.strip,(x,y),2,self.color,-1,AA)
            elif previous is not None:
                cv.line(self.strip,previous,(x,y),self.color,2,AA)
            previous = (x,y)

    def render(self, frame, y, now, value):
        right = self.x(now)
        frame[y:y+PLOT_HEIGHT+1,PLOT_X:PLOT_X+PLOT_WIDTH+1] = self.strip[:,right-PLOT_WIDTH:right+1]
        if np.isfinite(value):
            if self.kind=='pressure':
                last = np.searchsorted(self.times,now,side='right')-1
                x = PLOT_X+PLOT_WIDTH + self.x(self.times[last])-right
                cv.line(frame,(x,y+self.y(value)),(PLOT_X+PLOT_WIDTH,y+self.y(value)),self.color,2,AA)
            if self.kind!='flow':
                cv.circle(frame,(PLOT_X+PLOT_WIDTH,y+self.y(value)),5,self.color,-1,AA)

class BenchClip:
    def __init__(self, folder, inputs):
        self.name = folder.name
        self.title, self.framing, windows = SPECIMENS[self.name]
        self.video = inputs/'video'/(self.name+'.mp4')
        self.rows = table(folder/'frames-with-pressure.csv')
        self.times = series(self.rows,'arduino_s_est')
        self.source_times = series(self.rows,'video_s')
        self.pts = np.rint(self.source_times*90000).astype(np.int64)
        self.cycles = table(folder/'cycles.csv')
        self.on = series(self.cycles,'on_arduino_s')
        self.off = series(self.cycles,'off_arduino_s')
        self.selections = [(int(np.searchsorted(self.times,self.on[n-1]-lead)),
                            int(np.searchsorted(self.times,self.off[n-1]+tail)))
                           for n,lead,tail in windows]
        self.marks = [{} for _ in self.rows]
        self.long = self.name in ('TC_00001','TC_00003')
        if not self.long:
            for mark in table(folder/'individual-marks.csv'):
                self.marks[int(mark['frame'])][mark['id']] = np.array([float(mark['x_px']),float(mark['y_px'])])
        self.measurement = self.deformation()
        info = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        log = inputs/'pressure_sensor'/info['clock']['log']
        events = relay_times(log)
        self.events = events
        pressure,flow = bench_samples(log)
        self.pressure = pressure
        self.flow = flow
        self.flow_times = np.array([r[0] for r in flow])
        flow_values = np.array([v if flag=='OK' else np.nan for t,v,flag,latch in flow])
        pulses = list(zip(events[::2],events[1::2]))
        start, stop = self.times[0],self.times[-1]
        pressure_floor = {'TC_00001':-40, 'TC_00003':-60}.get(self.name,-70)
        plot_specs = [(pressure[:,0],pressure[:,1],(pressure_floor,5),SKY,'pressure'),
                      (self.flow_times,flow_values,(-1600,1600),AMBER,'flow'),
                      (self.times,self.measurement,self.limits,TEAL,'motion')]
        self.plots = [Plot(t,v,domain,col,start,stop,pulses,kind) for t,v,domain,col,kind in plot_specs]
        self.background = self.layout()

    def deformation(self):
        # Use the same pre-pulse windows as cycles.csv. Reset before each new pulse.
        idx = np.clip(np.searchsorted(self.on-.7,self.times,side='right')-1,0,len(self.on)-1)
        if self.name=='TC_00002 (2)':
            self.metric,self.unit,self.limits = 'Lower-left marker shift','px',(0,40)
            xy = np.array([m.get('BL',[np.nan,np.nan]) for m in self.marks])
            centers = []
            for t in self.on:
                pre = xy[(self.times>=t-.7)&(self.times<t-.1)]
                if np.isfinite(pre[:,0]).sum()<5:
                    centers.append([np.nan,np.nan])
                else:
                    centers.append(np.nanmedian(pre,axis=0))
            return np.linalg.norm(xy-np.array(centers)[idx],axis=1)
        if self.long:
            self.metric,self.unit,self.limits = 'Projected height loss','%',(-5,50)
            field = 'body_height_px'
        else:
            self.metric,self.unit,self.limits = 'Segmented area loss','%',(-5,30)
            field = 'body_area_px2'
        reference = series(self.cycles,'pre_'+field)[idx]
        return 100*(1-series(self.rows,field)/reference)

    def layout(self):
        frame = np.full((HEIGHT,WIDTH,3), BG, np.uint8)
        cv.rectangle(frame,(30,28),(42,59),TEAL,-1)
        label(frame,'ACTUATOR LAB',56,54,23,TEAL,'segoeuib')
        label(frame,self.title,267,55,31,WHITE,'segoeuib')
        label(frame,self.name,938,53,22,FADED,right=True)
        cv.line(frame,(30,77),(1250,77),GRID,1)
        for i,(plot,title) in enumerate(zip(self.plots,['Pressure','Flow',self.metric])):
            y=94+178*i
            cv.rectangle(frame,(531,y),(1250,y+170),PANEL,-1)
            label(frame,title,551,y+35,23,plot.color,'segoeuib')
            for val,dy in [(plot.high,58),(plot.low,161)]:
                label(frame,number(val,0),591,y+dy,17,FADED,'consola',right=True)
        for n in range(HISTORY+1):
            x=PLOT_X+PLOT_WIDTH-n*SCALE
            label(frame,f'−{n} s' if n else 'Now',x-17,648,17,FADED)
        cv.rectangle(frame,(536,675),(552,690),BAND,-1)
        label(frame,'Relay ON',560,690,17,FADED)
        label(frame,'×',670,692,24,PINK,'segoeuib')
        label(frame,'Excluded flow',691,690,17,FADED)
        return frame

    def draw_photo(self,canvas,source,anchor,index):
        row=self.rows[index]
        x,y,w,h=PHOTO
        dx,dy,crop_w=self.framing
        crop_h=round(crop_w*h/w)
        origin=np.rint(np.array(anchor)*2+[dx,dy]-np.array([crop_w,crop_h])/2).astype(int)
        left,top=origin
        crop=source[top:top+crop_h,left:left+crop_w]
        tile=cv.resize(crop,(w,h),interpolation=cv.INTER_CUBIC)
        scale=np.array([w/crop_w,h/crop_h])
        def project(p):
            return np.rint((p-origin+.5)*scale-.5).astype(np.int32)
        if row['status']=='body':
            small=resize(source)
            g,mask,contour,tip=metrics(small,anchor)
            if g['height']*2!=float(row['body_height_px']):
                raise ValueError(f'Frame alignment mismatch: {self.name}, frame {index}')
            cv.drawContours(tile,[project(2*contour)],-1,MARK,2,AA)
            if self.long and row['orientation_deg']:
                curve=body_centerline(mask,contour,anchor,end_face(small,mask,tip))
                if curve is not None:
                    draw_centerline(tile,curve*2-origin+.5-.5/scale,scale,3)
            if not self.long:
                marks=self.marks[index]
                if len(marks)==4:
                    corners=np.array([project(marks[k]) for k in ('TL','TR','BR','BL')])
                    cv.polylines(tile,[corners],True,WHITE,2,AA)
                for key,point in marks.items():
                    p=project(point)
                    color=AXIS if key=='BL' and self.name=='TC_00002 (2)' else MARK
                    cv.circle(tile,p,10,BG,4,AA)
                    cv.circle(tile,p,10,color,3,AA)
        else:
            cv.rectangle(tile,(12,h-44),(223,h-10),BG,-1)
            label(tile,'Contour unavailable',22,h-20,18,WHITE)
        canvas[y:y+h,x:x+w]=tile
        if self.long:
            label(canvas,'Height',30,687,20,FADED)
            label(canvas,number(float(row['body_height_px'] or 'nan'),0)+' px',110,688,23,WHITE)
            label(canvas,'Smoothed axis' if row['orientation_deg'] else 'Axis unavailable',508,687,18,SKY,right=True)
        else:
            label(canvas,f'Markers   {len(self.marks[index])}/4',30,687,20,FADED)
            span=number(float(row['mean_span_px'] or 'nan'),1)
            label(canvas,'Mean spacing   '+span+' px',508,687,19,WHITE,right=True)

    def frame(self,source,anchor,index):
        now=self.times[index]
        canvas=self.background.copy()
        self.draw_photo(canvas,source,anchor,index)
        label(canvas,clock_text(self.source_times[index]),1250,54,25,WHITE,'consola',True)
        cycle=np.searchsorted(self.on-.7,now,side='right')
        label(canvas,'Cycle '+(f'{cycle:02d}' if cycle else '—')+f' / {len(self.on):02d}',1102,53,20,FADED,right=True)
        active=bool(np.searchsorted(self.events,now,side='right')%2)
        cv.rectangle(canvas,(42,106),(169,141),BG,-1)
        cv.circle(canvas,(59,123),5,TEAL if active else FADED,-1,AA)
        label(canvas,'Relay ON' if active else 'Relay OFF',73,130,18,WHITE)
        ip=np.searchsorted(self.pressure[:,0],now,side='right')-1
        iq=np.searchsorted(self.flow_times,now,side='right')-1
        pressure=np.nan
        if ip>=0 and now<=self.pressure[-1,0] and now-self.pressure[ip,0]<=.15:
            pressure=self.pressure[ip,1]
        flow=np.nan
        status='No sample'
        fault=''
        if iq>=0 and now<=self.flow_times[-1] and now-self.flow_times[iq]<=.55:
            t,reading,status,fault=self.flow[iq]
            if status=='OK':
                flow=reading
            else:
                status=status.replace('_',' ').title()
        for i,(value,unit,precision) in enumerate([(pressure,'kPa',2),(flow,'sccm',0),(self.measurement[index],self.unit,1)]):
            y=94+i*178
            self.plots[i].render(canvas,y+51,now,value)
            if i==1 and not np.isfinite(value):
                label(canvas,status,1233,y+35,24,PINK if fault else FADED,'segoeuib',True)
            else:
                label(canvas,number(value,precision)+' '+unit,1233,y+36,29,WHITE,'segoeuib',True)
        label(canvas,'10 Hz',677,128,16,FADED)
        label(canvas,'2 Hz',622,306,16,FADED)
        if fault=='YES':
            label(canvas,'Flow fault latched',1249,690,17,AMBER,right=True)
        return canvas

def encode_clip(folder, inputs, work):
    cv.setNumThreads(1)
    clip=BenchClip(folder,inputs)
    cap=cv.VideoCapture(str(clip.video))
    anchor=find_anchor(cap)
    cap.set(cv.CAP_PROP_POS_FRAMES,0)
    target=work/(clip.name+'.mp4')
    forced={0,*(start for start,_ in clip.selections)}
    try:
        with av.open(str(target),'w') as container:
            video=container.add_stream('libx264', rate=30)
            video.width=WIDTH
            video.height=HEIGHT
            video.pix_fmt='yuv420p'
            video.time_base=TIME_BASE
            video.codec_context.time_base=TIME_BASE
            video.codec_context.thread_count=3
            # Closed GOPs without B-frames let both edits reuse the same frames.
            video.options={'preset':'veryfast','crf':'19','bf':'0','g':'60','forced-idr':'1'}
            for i,pts in enumerate(clip.pts):
                ok,source=cap.read()
                if not ok or abs(cap.get(cv.CAP_PROP_POS_MSEC)/1000-clip.source_times[i])>.001:
                    raise ValueError(f'Cannot verify video timestamp at frame {i}')
                frame=av.VideoFrame.from_ndarray(clip.frame(source,anchor,i),format='bgr24')
                frame.pts=int(pts)
                frame.time_base=TIME_BASE
                if i in forced:
                    frame.pict_type=av.video.frame.PictureType.I
                for packet in video.encode(frame):
                    container.mux(packet)
            for packet in video.encode():
                container.mux(packet)
    finally:
        cap.release()
    print(clip.name,len(clip.rows),'frames rendered',flush=True)
    return target,clip.selections,len(clip.rows)

def assemble(parts, target, highlights):
    expected=0
    offset=0
    with av.open(str(target),'w',options={'movflags':'+faststart'}) as movie:
        output=None
        for path,selections,count in parts:
            ranges=selections if highlights else [(0,count)]
            with av.open(str(path)) as clip:
                stream=clip.streams.video[0]
                if output is None:
                    output=movie.add_stream_from_template(stream)
                    output.time_base=TIME_BASE
                assert stream.time_base==TIME_BASE
                section=0
                first=None
                for i,packet in enumerate(p for p in clip.demux(stream) if p.pts is not None):
                    start,stop=ranges[section]
                    if i<start:
                        continue
                    if i==start:
                        if not packet.is_keyframe:
                            raise ValueError(f'Clip {path.name} must start at a key frame: {i}')
                        first=packet.pts
                    if packet.pts!=packet.dts:
                        raise ValueError('Unexpected packet reordering')
                    packet.pts=packet.dts=offset+packet.pts-first
                    packet.stream=output
                    next_pts=packet.pts+(packet.duration or 3000)
                    movie.mux(packet)
                    expected+=1
                    if i+1==stop:
                        offset=next_pts
                        section+=1
                        if section==len(ranges):
                            break
                assert section==len(ranges)
    with av.open(str(target)) as movie:
        assert movie.streams.video[0].frames==expected
    print(target.name,expected,'frames',round(offset/90000,2),'seconds',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bench_export',type=Path)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    args.destination.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.destination) as scratch:
        work=Path(scratch)
        with ProcessPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(encode_clip,args.bench_export/name,args.inputs,work) for name in SPECIMENS]
            parts=[job.result() for job in jobs]
        for short,filename in [(True,'Actuator-highlights.mp4'),(False,'Actuator-full.mp4')]:
            assemble(parts,work/filename,short)
            (work/filename).replace(args.destination/filename)

if __name__=='__main__':
    main()
