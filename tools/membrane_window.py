"""Audit four-patch seeds from membrane_probe on neighboring frames.
Selects the longest common four-pair interval amongst eligible seeds, independent
of the direction or amplitude of measured length changes. Labels A-D are local.
"""
import argparse
import csv
from pathlib import Path
from collections import defaultdict
import cv2 as cv
import numpy as np
from membrane_probe import best_four, patches, head_ellipse, visible_outline, working_frame

def textured_pair(gray, contour):
    region=np.zeros_like(gray)
    cv.drawContours(region,[contour],-1,255,-1)
    pts=cv.goodFeaturesToTrack(gray,60,.008,3,mask=region,blockSize=5)
    if pts is None:return None
    pts=pts[:,0]
    scores=np.array([cv.getRectSubPix(gray,(15,15),tuple(p)).std() for p in pts])
    valid=scores>=2.7
    pts=pts[valid];scores=scores[valid]
    if len(pts)<2:return None
    dist=np.linalg.norm(pts[:,None]-pts[None,:],axis=2)
    quality=dist*np.minimum(1,np.minimum(scores[:,None],scores[None,:])/5)
    quality[dist<12]=0
    if not quality.any():return None
    i,j=np.unravel_index(quality.argmax(),quality.shape)
    return pts[[i,j]]

def follow_pair(first,previous,current,original,points):
    opts=dict(winSize=(17,17),maxLevel=2,
              criteria=(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_COUNT,25,.03))
    start=points.reshape(2,1,2)
    dest,status,err=cv.calcOpticalFlowPyrLK(previous,current,start,None,**opts)
    if dest is None or not status.all() or not np.isfinite(dest).all() or err.max()>16:return None
    back,st,_=cv.calcOpticalFlowPyrLK(current,previous,dest,None,**opts)
    if back is None or not st.all() or np.linalg.norm(back-start,axis=2).max()>1:return None
    # Match each original image patch directly near the flow estimate to limit cumulative drift.
    for a,b in zip(original,dest[:,0]):
        h,w=first.shape
        if min(a[0],w-1-a[0],a[1],h-1-a[1])<8 or min(b[0],w-1-b[0],b[1],h-1-b[1])<12:return None
        ref=cv.getRectSubPix(first,(15,15),tuple(map(float,a)))
        area=cv.getRectSubPix(current,(23,23),tuple(map(float,b)))
        if np.std(ref)<2.5:return None
        resp=cv.matchTemplate(area,ref,cv.TM_CCOEFF_NORMED)
        _,score,_,peak=cv.minMaxLoc(resp)
        if score<.80 or np.linalg.norm(np.array(peak)-4)>2:return None
    return dest[:,0]



def audit(video, probe, output):
    with (probe/'regions.csv').open() as stream:
        groups=defaultdict(list)
        for row in csv.DictReader(stream):
            if row['in_four']=='1' and row['point1_x_work_px']:
                groups[int(row['frame'])].append(row)
    anchors=sorted(t for t,rs in groups.items() if len(rs)==4)
    if not anchors:raise ValueError("No complete four-pair seed")
    output.mkdir(exist_ok=False)
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened():raise ValueError("Cannot open input")
    fps=cap.get(cv.CAP_PROP_FPS)
    count=int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    cache={}
    def fetch(t):
        if t not in cache:
            cap.set(cv.CAP_PROP_POS_FRAMES,t)
            ok,image=cap.read()
            if not ok:raise ValueError(f"Cannot decode {t}")
            image=working_frame(image)
            cache[t]=image,cv.cvtColor(image,cv.COLOR_BGR2GRAY)
        return cache[t]
    def seed(t):
        image,gray=fetch(t)
        mask=visible_outline(image)[0]
        if mask is None:return None
        found,fit=patches(gray,mask)
        four=best_four(found,fit)
        if len(four)!=4:return None
        four.sort(key=lambda r:np.arctan2(r[0][0]-fit[0][0],fit[0][1]-r[0][1])%(2*np.pi))
        pairs=[textured_pair(gray,c) for _,c,_ in four]
        if any(p is None for p in pairs):return None
        return np.float32(pairs)
    def trace(t):
        original=seed(t)
        if original is None:return {}
        first=fetch(t)[1]
        data={t:original}
        for step in (-1,1):
            pairs=original.copy()
            previous=first
            for off in range(1,31):
                j=t+step*off
                if j<0 or j>=count:break
                current=fetch(j)[1]
                updated=[follow_pair(first,previous,current,a,b) for a,b in zip(original,pairs)]
                if any(p is None for p in updated):break
                pairs=np.array(updated)
                data[j]=pairs
                previous=current
        return data
    best=None
    try:
        with (output/'seed-audit.csv').open('x',newline='') as stream:
            table=csv.writer(stream);table.writerow(('seed','first','last','all_four_frames'))
            for t in anchors:
                data=trace(t)
                if not data:
                    table.writerow((t,'','',0))
                    continue
                table.writerow((t,min(data),max(data),len(data)))
                if best is None or len(data)>len(best[1]):best=(t,data)
                cache={j:entry for j,entry in cache.items() if t-30<=j<=t+30}
        if best is None:raise ValueError('No textured four-pair seed')
        anchor,data=best
        original=seed(anchor)
        base=np.linalg.norm(original[:,0]-original[:,1],axis=1)
        colors=[(0,40,255),(255,95,0),(50,200,50),(235,65,215)]
        times=sorted(data)
        cap.set(cv.CAP_PROP_POS_FRAMES,times[0])
        panels=[]
        requested=set([times[0],anchor,times[-1]])
        raw={}
        for j in times:
            im,_=fetch(j)
            mask=visible_outline(im)[0]
            fit=head_ellipse(mask) if mask is not None else None
            raw[j]=(np.linalg.norm(data[j][:,0]-data[j][:,1],axis=1),None if fit is None else float(np.sqrt(np.prod(fit[1]))))
            if j in requested:
                painted=im.copy()
                for k,points in enumerate(data[j]):
                    a,b=np.rint(points).astype(int)
                    cv.line(painted,a,b,colors[k],2,cv.LINE_AA)
                    for q in (a,b):cv.circle(painted,q,3,colors[k],-1,cv.LINE_AA)
                    cv.putText(painted,'ABCD'[k],a+[3,-4],cv.FONT_HERSHEY_SIMPLEX,.6,colors[k],2,cv.LINE_AA)
                # Same original aspect ratio and crop for both views.
                if fit is not None:
                    ctr,axes,_=fit;r=int(1.13*max(axes));x,y=map(round,ctr)
                    roi=np.s_[max(0,y-r):min(im.shape[0],y+r),max(0,x-r):min(im.shape[1],x+r)]
                    im,painted=im[roi],painted[roi]
                pane=np.hstack([im,painted])
                pane=cv.resize(pane,(640,round(pane.shape[0]*640/pane.shape[1])))
                title=np.full((30,640,3),245,np.uint8)
                cv.putText(title,f"Frame {j}  |  {j/fps:.2f} s  |  four candidate patches", (8,21),cv.FONT_HERSHEY_SIMPLEX,.52,(10,10,10),1,cv.LINE_AA)
                panels.append(np.vstack([title,pane]))
        scale0=raw[anchor][1]
        with (output/'four-pairs.csv').open('x',newline='') as stream:
            table=csv.writer(stream)
            table.writerow(('seed','frame','nominal_s','local_id','x1_work_px','y1_work_px','x2_work_px','y2_work_px','length_work_px','apparent_change_pct','head_normalized_change_pct'))
            for j in times:
                lengths,rad=raw[j]
                for k,points in enumerate(data[j]):
                    ratio=lengths[k]/base[k]
                    table.writerow((anchor,j,round(j/fps,4),'ABCD'[k],*np.round(points.flatten(),2),round(float(lengths[k]),3),round(float(100*(ratio-1)),3),'' if not rad or not scale0 else round(float(100*(ratio*scale0/rad-1)),3)))
        if not cv.imwrite(str(output/'four-pairs.png'),np.vstack(panels)):raise OSError("Preview write failed")
        print('eligible seeds',len(anchors),'best',anchor,'range',times[0],times[-1],'end-to-end apparent pct',np.round(100*(raw[times[-1]][0]/raw[times[0]][0]-1),2))
    finally:
        cap.release()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('video','probe','new_output'):parser.add_argument(name,type=Path)
    args=parser.parse_args()
    cv.setNumThreads(2)
    audit(args.video,args.probe,args.new_output)
