"""Offline OpenCV measurement of the hanging actuators. Outputs go in a new directory."""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from bench_shape import resize, mount, metrics, four_marks, body_centerline, end_face, draw_centerline
from bench_clock import clicks, relay_times, align, bench_samples

PROJECT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT/'bin/opencv-local/audio-decoder-pyav'))
LABELS = ('TL','TR','BL','BR')
SIDES = ((0,1),(2,3),(0,2),(1,3))
SIDE_NAMES = ('top','bottom','left','right')
METRICS = ['body_area_px2','body_width_px','body_height_px','distal_dx_px','distal_dy_px',
           'orientation_deg','mask_iou','distal_sensitivity_px']
MARK_COLS = [f'{name}_{axis}_px' for name in LABELS for axis in ('x','y')]
MARK_COLS += [f'{side}_span_px' for side in SIDE_NAMES] + ['mean_span_px']


def find_anchor(cap):
    estimates = []
    count = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    for index in np.linspace(0,count-1,9,dtype=int):
        cap.set(cv.CAP_PROP_POS_FRAMES,int(index))
        ok, image = cap.read()
        if ok:
            estimate = mount(resize(image))
            if estimate is not None:
                estimates.append(estimate)
    cap.set(cv.CAP_PROP_POS_FRAMES,0)
    if len(estimates)<5:
        raise ValueError("The fixed bench mount was not recognized")
    return tuple(np.median(estimates,axis=0).astype(int))


def save_table(path,rows,fields):
    with path.open('x',encoding='utf-8-sig',newline='') as target:
        writer=csv.DictWriter(target,fields)
        writer.writeheader()
        writer.writerows(rows)


def process_video(video, output):
    output.mkdir()
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened():raise ValueError(f"Unable to decode {video}")
    writer=None
    rows=[]
    examples=[]
    try:
        anchor=find_anchor(cap)
        ok,reference=cap.read()
        first_shape=metrics(resize(reference),anchor) if ok else None
        compact=bool(first_shape and first_shape[0]["height"]<1.6*first_shape[0]["width"])
        cap.set(cv.CAP_PROP_POS_FRAMES,0)
        count=int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        fps=cap.get(cv.CAP_PROP_FPS)
        example_indices=set(np.linspace(0,count-1,8,dtype=int))
        previous_time=-1
        for index in range(count):
            ok,source=cap.read()
            if not ok:raise ValueError(f"Decode stopped at frame {index}")
            time=cap.get(cv.CAP_PROP_POS_MSEC)/1000
            if time<=previous_time:raise ValueError("Non-increasing video presentation time")
            previous_time=time
            frame=resize(source)
            if writer is None:
                h,w=frame.shape[:2]
                writer=cv.VideoWriter(str(output/'overlay.mp4'),cv.VideoWriter_fourcc(*'mp4v'),fps/3,(w,h))
                if not writer.isOpened():raise ValueError("Preview encoder unavailable")
            sx=source.shape[1]/frame.shape[1]
            sy=source.shape[0]/frame.shape[0]
            row=dict(frame=index,video_s=round(time,6),status='missing',four_marks=0)
            fixture=mount(frame)
            stable=fixture is not None and abs(fixture[1]-anchor[1])<=5
            shape=metrics(frame,anchor) if stable else None
            if not stable:row['status']='fixture_uncertain'
            if shape is not None:
                g,mask,contour,tip=shape
                row.update(status='body',body_area_px2=round(g['area']*sx*sy,1),
                           body_width_px=round(g['width']*sx,1),body_height_px=round(g['height']*sy,1),
                           mask_iou=round(g['iou'],4),distal_sensitivity_px=round(g['tip_sensitivity']*sx,2))
                endpoint = end_face(frame, mask, tip) if not compact else tip
                cv.drawContours(frame,[contour],-1,(0,170,255),1,cv.LINE_AA)
                if g['tip_sensitivity']<=max(3,.06*g['dist']):
                    row.update(distal_dx_px=round(g['dx']*sx,1),distal_dy_px=round(g['dy']*sy,1),
                               orientation_deg=round(g['angle'],2))
                    if compact:
                        cv.line(frame,anchor,tuple(tip.round().astype(int)),(255,195,70),1,cv.LINE_AA)
                    else:
                        path = body_centerline(mask, contour, anchor, endpoint)
                        if path is not None:
                            draw_centerline(frame, path)
                points=four_marks(source,mask,contour) if compact else None
                if points is not None:
                    row['four_marks']=1
                    for label,p in zip(LABELS,points):
                        row[label+'_x_px'],row[label+'_y_px']=np.round(p,2)
                    lengths=[np.linalg.norm(points[a]-points[b]) for a,b in SIDES]
                    for name,value in zip(SIDE_NAMES,lengths):
                        row[name+'_span_px']=round(float(value),3)
                    row['mean_span_px']=round(float(np.mean(lengths)),3)
                    pts=np.rint(points/[sx,sy]).astype(int)
                    cv.polylines(frame,[pts[[0,1,3,2]]],True,(220,65,215),1,cv.LINE_AA)
                    for label,pos in zip(LABELS,pts):
                        cv.circle(frame,pos,2,(0,30,255),-1)
                        cv.putText(frame,label,pos+[2,-3],cv.FONT_HERSHEY_SIMPLEX,.32,(10,10,140),1,cv.LINE_AA)
            rows.append(row)
            cv.rectangle(frame,(0,0),(frame.shape[1],28),(24,24,24),-1)
            cv.putText(frame,f"#{index}  {time:.2f}s   {row['status']}   marks {4*row['four_marks']}",
                       (6,20),cv.FONT_HERSHEY_SIMPLEX,.46,(245,245,245),1,cv.LINE_AA)
            if index%3==0:writer.write(frame)
            if index in example_indices:
                x,y=anchor
                tile=frame[max(0,y-18):min(frame.shape[0],y+217),max(0,x-105):min(frame.shape[1],x+145)]
                cv.putText(tile,f"{time:.2f}s",(5,16),cv.FONT_HERSHEY_SIMPLEX,.45,(50,30,195),1,cv.LINE_AA)
                examples.append(tile.copy())
        if not cv.imwrite(str(output/'review.png'),np.vstack([np.hstack(examples[i:i+2]) for i in range(0,8,2)])):
            raise OSError("Preview image write failed")
    finally:
        cap.release()
        if writer is not None:writer.release()
    fields=['frame','video_s','status','four_marks',*METRICS,*MARK_COLS]
    save_table(output/'geometry.csv',rows,fields)
    return rows,fields


def choose_log(video, logs):
    if not logs:
        return None, None
    peaks,strength,duration=clicks(video)
    trials=[]
    for path in logs:
        candidate=align(relay_times(path),peaks,strength,duration)
        if candidate is not None:
            trials.append((candidate['score'],path,candidate))
    trials.sort(key=lambda t:t[0],reverse=True)
    if not trials:return None,None
    score,path,result=trials[0]
    margin=score-trials[1][0] if len(trials)>1 else score
    if margin<3 or result['n']<8 or result['span']<15 or result['n']<.7*result['expected']:
        return None,None
    # Hold out the last third of matched events to check extrapolation across the recording.
    audio=np.array(result['audio']);events=np.array(result['events'])
    k=max(3,2*len(events)//3)
    prediction=np.polyval(np.polyfit(audio[:k],events[:k],1),audio[k:])
    heldout=float(np.max(abs(prediction-events[k:])))
    if heldout>.045:return None,None
    result.update(log=path.name,runner_up_margin=round(margin,3),heldout_max_s=heldout)
    return path,result


def nearest(times,t):
    j=times.searchsorted(t)
    return min(range(max(0,j-1),min(len(times),j+1)),key=lambda i:abs(times[i]-t))


def attach_data(rows,log,clock):
    pressure,flow=bench_samples(log)
    ft=np.array([r[0] for r in flow])
    for row in rows:
        t=row['video_s']*clock['slope']+clock['offset']
        row['arduino_s_est']=round(t,5)
        j=nearest(pressure[:,0],t)
        if pressure[0,0]<=t<=pressure[-1,0] and abs(pressure[j,0]-t)<=.075:
            row.update(pressure_kPa=pressure[j,1],pressure_arduino_s=pressure[j,0],
                       pressure_dt_ms=round(1000*(pressure[j,0]-t),1))
        j=nearest(ft,t)
        if ft[0]<=t<=ft[-1] and abs(ft[j]-t)<=.28:
            row.update(flow_raw_sccm=flow[j][1],flow_status=flow[j][2],fault_latched=flow[j][3],
                       flow_arduino_s=ft[j])
    return pressure


def cycles(rows,log):
    def med(group,key):
        vals=[r[key] for r in group if key in r]
        return float(np.median(vals)) if len(vals)>=5 else None
    data=log.read_bytes()
    import re
    events=[(m[1],int(m[2])/1000) for m in re.finditer(rb'# Relay 1 (ON|OFF)[^\x00]{0,80}?ms=(\d+)',data)]
    out=[]
    for (s,on),(e,off) in zip(events,events[1:]):
        if s!=b'ON' or e!=b'OFF':continue
        before=[r for r in rows if on-.7<=r['arduino_s_est']<on-.1]
        loaded=[r for r in rows if off-.65<=r['arduino_s_est']<off-.05]
        pa,pb=med(before,'pressure_kPa'),med(loaded,'pressure_kPa')
        if pa is None or pb is None:continue
        record=dict(on_arduino_s=on,off_arduino_s=off,pre_kPa=round(pa,2),loaded_kPa=round(pb,2),
                    pre_frames=len(before),loaded_frames=len(loaded))
        for key in ('body_height_px','body_area_px2','mean_span_px','orientation_deg'):
            a,b=med(before,key),med(loaded,key)
            if a is None or b is None:continue
            record['pre_'+key]=round(a,2)
            record['loaded_'+key]=round(b,2)
            if key=='orientation_deg':
                record['change_deg']=round(b-a,2)
            elif a>0:record[key+'_change_pct']=round(100*(b/a-1),2)
        out.append(record)
    return out


def plot(rows,out):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    t=[r['video_s'] for r in rows]
    fig,ax=plt.subplots(3,1,figsize=(10,6.4),sharex=True)
    keys=['pressure_kPa','body_height_px','mean_span_px' if any(r['four_marks'] for r in rows) else 'orientation_deg']
    labels=['Pressure (kPa)','Body height (px)','Mean marker spacing (px)' if keys[2]=='mean_span_px' else 'Projected angle (deg)']
    for a,key,label in zip(ax,keys,labels):
        a.plot(t,[r.get(key,np.nan) for r in rows],linewidth=1)
        a.set_ylabel(label);a.grid(alpha=.22)
    ax[-1].set_xlabel('Video time (s)')
    fig.suptitle(out.name);fig.tight_layout();fig.savefig(out/'deformation.png',dpi=145);plt.close(fig)


def run(video_dir,log_dir,output):
    output.mkdir(exist_ok=False)
    logs=[] if log_dir == Path('-') else sorted(log_dir.glob('*.teleplot'))
    summary=[]
    for video in sorted(video_dir.glob('*.mp4')):
        out=output/video.stem
        rows,fields=process_video(video,out)
        log,clock=choose_log(video,logs)
        item=dict(video=video.name,frames=len(rows),body_frames=sum('body_height_px' in r for r in rows),
                  four_mark_frames=sum(r['four_marks'] for r in rows),clock=clock)
        if log is not None:
            attach_data(rows,log,clock)
            save_table(out/'frames-with-pressure.csv',rows,fields+['arduino_s_est','pressure_kPa','pressure_arduino_s',
                       'pressure_dt_ms','flow_raw_sccm','flow_arduino_s','flow_status','fault_latched'])
            measurements=cycles(rows,log)
            if measurements:
                save_table(out/'cycles.csv',measurements,list(dict.fromkeys(k for r in measurements for k in r)))
            if measurements and item["four_mark_frames"]:
                from bench_individual import individual, marker_review
                individual(video,out)
                marker_review(video,out)
        plot(rows,out)
        summary.append(item)
        (out/'summary.json').write_text(json.dumps(item,indent=2),encoding='utf-8')
        print(video.name,item['frames'],item['body_frames'],item['four_mark_frames'],log,flush=True)
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('videos', type=Path, help='Directory of MP4 recordings')
    parser.add_argument('logs', type=Path, help='Teleplot directory or - for geometry only')
    parser.add_argument('new_output', type=Path, help='New directory for results')
    args=parser.parse_args()
    cv.setNumThreads(2)
    run(args.videos,args.logs,args.new_output)
