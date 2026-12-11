"""Track a visible individual mark between independently detected four-mark frames."""
import csv
from pathlib import Path
import cv2 as cv
import numpy as np
from bench_shape import resize, metrics, four_marks
from bench_deformation import find_anchor, LABELS, save_table


def bracketed(points, complete, width):
    """Keep contiguous same-quadrant observations bracketed by full detections."""
    accepted=np.full_like(points,np.nan)
    for k in range(4):
        ids=np.flatnonzero(np.isfinite(points[:,k]).all(axis=1))
        if not len(ids):continue
        jumps=np.linalg.norm(np.diff(points[ids,k],axis=0),axis=1)
        breaks=(np.diff(ids)>1)|(jumps>np.maximum(5,.10*width[ids[1:]]))
        for group in np.split(ids,np.flatnonzero(breaks)+1):
            anchors=group[complete[group]]
            if len(anchors)<2:continue
            keep=group[(group>=anchors[0])&(group<=anchors[-1])]
            accepted[keep,k]=points[keep,k]
    return accepted


def individual(video,out):
    with (out/'frames-with-pressure.csv').open(encoding='utf-8-sig') as file:
        rows=list(csv.DictReader(file))
    complete=np.array([r['four_marks']=='1' for r in rows])
    if not complete.any():return
    width=np.array([float(r['body_width_px'] or 0) for r in rows])
    points=np.full((len(rows),4,2),np.nan)
    cap=cv.VideoCapture(str(video))
    try:
        anchor=find_anchor(cap)
        for i,row in enumerate(rows):
            ok,image=cap.read()
            if not ok:raise ValueError(f"Decode interrupted at frame {i}")
            if row['status']!='body':continue
            if complete[i]:
                points[i]=[[float(row[name+'_x_px']),float(row[name+'_y_px'])] for name in LABELS]
                continue
            shape=metrics(resize(image),anchor)
            if shape is None:continue
            _,mask,contour,_=shape
            candidate=four_marks(image,mask,contour,partial=True)
            if candidate is not None:points[i]=candidate
    finally:
        cap.release()
    tracked=bracketed(points,complete,width)
    data=[]
    for i,rs in enumerate(tracked):
        for k,pos in enumerate(rs):
            if np.isfinite(pos).all():
                data.append(dict(frame=i,video_s=rows[i]['video_s'],pressure_kPa=rows[i]['pressure_kPa'],
                                 id=LABELS[k],x_px=pos[0],y_px=pos[1],complete_detection=int(complete[i])))
    save_table(out/'individual-marks.csv',data,['frame','video_s','pressure_kPa','id','x_px','y_px','complete_detection'])
    with (out/'cycles.csv').open(encoding='utf-8-sig') as f:
        cycles=list(csv.DictReader(f))
    times=np.array([float(r['arduino_s_est']) for r in rows])
    changes=[]
    for cycle in cycles:
        on,off=map(float,(cycle['on_arduino_s'],cycle['off_arduino_s']))
        for k,name in enumerate(LABELS):
            valid=np.isfinite(tracked[:,k]).all(axis=1)
            pre=tracked[valid&(times>=on-.7)&(times<on-.1),k]
            end=tracked[valid&(times>=off-.65)&(times<off-.05),k]
            row={i:cycle[i] for i in ('on_arduino_s','pre_kPa','loaded_kPa')}
            row.update(id=name,pre_frames=len(pre),loaded_frames=len(end))
            if min(len(pre),len(end))>=5:
                delta=np.median(end,axis=0)-np.median(pre,axis=0)
                row.update(dx_px=round(delta[0],2),dy_px=round(delta[1],2),distance_px=round(np.linalg.norm(delta),2))
            changes.append(row)
    save_table(out/'individual-cycles.csv',changes,['on_arduino_s','pre_kPa','loaded_kPa','id','pre_frames','loaded_frames','dx_px','dy_px','distance_px'])



def marker_review(video,out):
    import collections
    with (out/'individual-cycles.csv').open(encoding='utf-8-sig') as file:
        cycles=list(csv.DictReader(file))
    chosen=next((r for r in cycles if r['distance_px'] and float(r['loaded_kPa'])<float(r['pre_kPa'])-5),None)
    if chosen is None:return
    on=float(chosen['on_arduino_s'])
    with (out/'cycles.csv').open(encoding='utf-8-sig') as file:
        off=next(float(r['off_arduino_s']) for r in csv.DictReader(file) if float(r['on_arduino_s'])==on)
    with (out/'frames-with-pressure.csv').open(encoding='utf-8-sig') as file:
        rows=list(csv.DictReader(file))
    marks=collections.defaultdict(dict)
    with (out/'individual-marks.csv').open(encoding='utf-8-sig') as file:
        for r in csv.DictReader(file):
            marks[int(r['frame'])][r['id']]=np.array([float(r['x_px']),float(r['y_px'])])
    panels=[]
    colors=[(0,40,245),(235,100,0),(40,165,25),(210,20,190)]
    cap=cv.VideoCapture(str(video))
    try:
        for target in (on-.4,on+.5,off-.35):
            options=[(abs(float(r['arduino_s_est'])-target),i) for i,r in enumerate(rows)
                     if abs(float(r['arduino_s_est'])-target)<.3 and chosen['id'] in marks[i]]
            if not options:continue
            _,i=min(options)
            cap.set(cv.CAP_PROP_POS_FRAMES,i)
            ok,frame=cap.read()
            if not ok:continue
            if not panels:
                origin=np.median(list(marks[i].values()),axis=0).round().astype(int)
                if len(marks[i])<3:return
                baseline=marks[i]
            x,y=origin
            roi=frame[max(0,y-135):y+135,max(0,x-135):x+135]
            painted=frame.copy()
            for name,color in zip(LABELS,colors):
                if name not in marks[i]:continue
                p=tuple(marks[i][name].round().astype(int))
                if name in baseline:cv.line(painted,tuple(baseline[name].round().astype(int)),p,color,1,cv.LINE_AA)
                cv.circle(painted,p,5,color,2,cv.LINE_AA)
                cv.putText(painted,name,(p[0]+5,p[1]-5),cv.FONT_HERSHEY_SIMPLEX,.45,color,2,cv.LINE_AA)
            pair=np.hstack([roi,painted[max(0,y-135):y+135,max(0,x-135):x+135]])
            header=np.full((30,pair.shape[1],3),244,np.uint8)
            cv.putText(header,f"#{i}  {float(rows[i]['video_s']):.2f}s   {rows[i]['pressure_kPa']} kPa   visible {len(marks[i])}/4",
                       (6,21),cv.FONT_HERSHEY_SIMPLEX,.55,(24,24,24),1,cv.LINE_AA)
            panels.append(np.vstack([header,pair]))
    finally:cap.release()
    if panels and not cv.imwrite(str(out/'marks-under-load.png'),np.vstack(panels)):
        raise OSError("Marker review image write failed")
