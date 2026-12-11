"""Test a four-around-center layout and measure short image-space texture tracks.
All candidate identities are local tracklets. No opposite-face inference.
Usage: python -B tools/membrane_probe.py INPUT_VIDEO NEW_OUTPUT_DIRECTORY
"""
from pathlib import Path
import argparse
import cv2 as cv
import numpy as np
from yellow_outline import visible_outline, working_frame, ellipse

def head_geometry(mask):
    contours,_=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    outer=np.zeros_like(mask)
    cv.drawContours(outer,[max(contours,key=cv.contourArea)],-1,1,-1)
    dist=cv.distanceTransform(np.pad(outer,1),cv.DIST_L2,5)[1:-1,1:-1]
    _,radius,_,center=cv.minMaxLoc(dist)
    return np.array(center,dtype=float),radius,outer

def head_ellipse(mask):
    ctr,r,outer=head_geometry(mask)
    contours,_=cv.findContours(outer,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)
    points=max(contours,key=cv.contourArea).reshape(-1,2).astype(np.float32)
    h,w=mask.shape
    valid=(points[:,0]>2)&(points[:,0]<w-3)&(points[:,1]>2)&(points[:,1]<h-3)
    points=points[valid & (np.linalg.norm(points-ctr,axis=1)<1.32*r)]
    if len(points)<20:return None
    for _ in range(3):
        (x,y),(a,b),angle=cv.fitEllipse(points)
        if min(a,b)<r or max(a,b)>3.4*r or np.linalg.norm(np.array([x,y])-ctr)>.5*r:return None
        theta=np.deg2rad(angle)
        mat=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
        norm=(points-[x,y])@mat.T/[a*.5,b*.5]
        use=np.abs(np.linalg.norm(norm,axis=1)-1)<.08
        if use.sum()<20:return None
        points=points[use]
    ang=np.arctan2(norm[use,1],norm[use,0])
    bins=np.histogram(ang,bins=16,range=(-np.pi,np.pi))[0]
    if (bins>0).sum()<11:return None
    return np.array([x,y]),np.array([a/2,b/2]),mat
def patches(gray,mask):
    fit=head_ellipse(mask)
    if fit is None:return [],None
    ctr,axes,rotation=fit
    radius=float(np.mean(axes))
    y,x=np.ogrid[:gray.shape[0],:gray.shape[1]]
    roi=(np.hypot(x-ctr[0],y-ctr[1])<.94*radius)
    sm=cv.GaussianBlur(gray.astype(np.float32),(0,0),max(1,radius*.017))
    dog=cv.GaussianBlur(sm,(0,0),radius*.12)-sm
    found=[]
    for sign in [-1,1]:
        def detect(level):
            contours,_=cv.findContours(np.uint8((sign*dog>level)&roi),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
            result=[]
            for c in contours:
                area=cv.contourArea(c)
                if not .012*radius**2 < area < .53*radius**2:continue
                mom=cv.moments(c)
                p=np.float32([mom['m10']/area,mom['m01']/area])
                rr=np.linalg.norm(p-ctr)/radius
                if .22<rr<.82 and cv.pointPolygonTest(c,tuple(map(float,p)),True)>-2:
                    result.append((p,c))
            return result
        low,high=detect(3),detect(5)
        for p,c in low:
            related=[q for q,d in high if cv.pointPolygonTest(c,tuple(map(float,q)),False)>=0 and np.linalg.norm(q-p)<.12*radius]
            if len(related)==1:found.append((p,c,sign))
    return found,fit

def best_four(found,fit):
    import itertools
    if fit is None:return []
    ctr,axes,rotation=fit
    candidates=[]
    for group in itertools.combinations(found,4):
        xy=np.array([item[0] for item in group])-ctr
        norm=(xy@rotation.T/axes)@rotation
        radius=np.linalg.norm(norm,axis=1)
        angle=np.arctan2(norm[:,1],norm[:,0])
        ix=np.argsort(angle)
        gaps=np.diff(np.r_[angle[ix],angle[ix[0]]+2*np.pi])*180/np.pi
        if np.max(np.abs(gaps-90))>35 or np.std(radius)/np.mean(radius)>.23:continue
        loss=np.mean(np.abs(gaps-90))/90+np.std(radius)/np.mean(radius)
        candidates.append((loss,[group[i] for i in ix]))
    candidates.sort(key=lambda item:item[0])
    if not candidates or (len(candidates)>1 and candidates[1][0]-candidates[0][0]<.05):return []
    return candidates[0][1]
def pick_pair(gray,contour):
    region=np.zeros_like(gray)
    cv.drawContours(region,[contour],-1,255,-1)
    region=cv.dilate(region,ellipse(3))
    pts=cv.goodFeaturesToTrack(gray,30,.02,4,mask=region,blockSize=5)
    if pts is None or len(pts)<2:return None
    pts=pts[:,0]
    dist=np.linalg.norm(pts[:,None]-pts[None,:],axis=2)
    a,b=np.unravel_index(dist.argmax(),dist.shape)
    if dist[a,b]<12:return None
    return np.float32([pts[a],pts[b]])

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
        if min(a[0],w-1-a[0],a[1],h-1-a[1])<5 or min(b[0],w-1-b[0],b[1],h-1-b[1])<8:return None
        ref=cv.getRectSubPix(first,(11,11),tuple(map(float,a)))
        area=cv.getRectSubPix(current,(17,17),tuple(map(float,b)))
        if np.std(ref)<2.5:return None
        resp=cv.matchTemplate(area,ref,cv.TM_CCOEFF_NORMED)
        _,score,_,peak=cv.minMaxLoc(resp)
        if score<.80 or np.linalg.norm(np.array(peak)-3)>2:return None
    return dest[:,0]
def run(video,output):
    import csv
    from collections import Counter
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened():raise ValueError("Video cannot be opened")
    fps=cap.get(cv.CAP_PROP_FPS)
    expected=int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps<=0:raise ValueError("Missing video FPS")
    output.mkdir(exist_ok=False)
    next_id=0
    tracks={}
    previous=None
    tally=Counter()
    examples=[]
    best=None
    try:
        with (output/'frames.csv').open('x',newline='') as af,(output/'regions.csv').open('x',newline='') as bf:
            frames=csv.writer(af); observations=csv.writer(bf)
            frames.writerow(('frame','nominal_s','head_fit','patches','four_layout','four_pair_ids'))
            observations.writerow(('frame','nominal_s','track','polarity','in_four','center_x_work_px','center_y_work_px','patch_area_work_px2','initial_frame','point1_x_work_px','point1_y_work_px','point2_x_work_px','point2_y_work_px','pair_length_work_px','length_change_pct','head_normalized_change_pct'))
            t=0
            while True:
                ok,bgr=cap.read()
                if not ok:break
                frame=working_frame(bgr)
                gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
                mask,_,_=visible_outline(frame)
                found,fit=patches(gray,mask) if mask is not None else ([],None)
                four=best_four(found,fit)
                selected={id(c) for _,c,_ in four}
                measured_ids=[]
                fresh={}
                head_size=np.sqrt(np.prod(fit[1])) if fit is not None else 0
                predictions={}
                for key,track in tracks.items():
                    if t-track['start']>40:continue
                    pair=follow_pair(track['anchor'],previous,gray,track['original'],track['points'])
                    if pair is not None:predictions[key]=pair
                associations={}
                for key,pair in predictions.items():
                    old=tracks[key]
                    projected=old['center']+np.mean(pair-old['points'],axis=0)
                    matches=[j for j,(p,c,s) in enumerate(found)
                             if s==old['sign'] and np.linalg.norm(projected-p)<.14*head_size
                             and all(cv.pointPolygonTest(c,tuple(map(float,v)),True)>=-6 for v in pair)]
                    if len(matches)==1:associations.setdefault(matches[0],[]).append(key)
                drawing=frame.copy()
                for j,(p,c,s) in enumerate(found):
                    keys=associations.get(j,[])
                    in_four=id(c) in selected
                    color=(0,190,255) if in_four else (200,190,75)
                    cv.drawContours(drawing,[c],-1,color,1,cv.LINE_AA)
                    values=['']*8
                    key=None;change=None
                    if len(keys)==1:
                        key=keys[0];track=tracks[key];pair=predictions[key]
                    else:
                        pair=pick_pair(gray,c)
                        if pair is not None:
                            next_id+=1;key=next_id
                            track=dict(start=t,anchor=gray,original=pair.copy(),initial_size=head_size,sign=s)
                    if key is not None:
                        track.update(points=pair,center=p);fresh[key]=track
                        length=float(np.linalg.norm(pair[0]-pair[1]))
                        initial_length=float(np.linalg.norm(track['original'][0]-track['original'][1]))
                        ratio=length/initial_length
                        change=100*(ratio-1)
                        values=[track['start'],*np.round(pair.flatten(),2),round(length,3),round(change,3),
                                round(100*(ratio*track['initial_size']/head_size-1),3)]
                        cv.line(drawing,tuple(np.rint(pair[0]).astype(int)),tuple(np.rint(pair[1]).astype(int)),(255,80,240),1,cv.LINE_AA)
                        if in_four:measured_ids.append(key)
                        cv.putText(drawing,str(key),tuple(np.rint(p).astype(int)),cv.FONT_HERSHEY_SIMPLEX,.39,color,1,cv.LINE_AA)
                    observations.writerow((t,round(t/fps,4),key,s,int(in_four),*np.round(p,2),round(cv.contourArea(c),1),*values))
                frames.writerow((t,round(t/fps,4),int(fit is not None),len(found),int(bool(four)),
                                 ' '.join(map(str,sorted(measured_ids))) if len(measured_ids)==4 else ''))
                label=f"#{t}   {t/fps:.2f}s   patches {len(found)} | four-layout {int(bool(four))}"
                cv.rectangle(drawing,(0,0),(drawing.shape[1],28),(20,20,20),-1)
                cv.putText(drawing,label,(6,19),cv.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv.LINE_AA)
                def panel():
                    if fit is None:return drawing
                    ctr,axes,_=fit;r=int(max(axes)*1.20)
                    x,y=map(round,ctr);h,w=gray.shape
                    roi=np.s_[max(0,y-r):min(h,y+r),max(0,x-r):min(w,x+r)]
                    view=np.hstack([cv.resize(im[roi],(255,255)) for im in (frame,drawing)])
                    cv.rectangle(view,(0,0),(510,24),(24,24,24),-1)
                    cv.putText(view,label,(5,17),cv.FONT_HERSHEY_SIMPLEX,.47,(245,245,245),1,cv.LINE_AA)
                    return view
                if fit is not None and t in set(np.linspace(0,max(0,expected-1),6,dtype=int)):
                    examples.append(panel())
                if four and (best is None or len(measured_ids)>best[0]):best=(len(measured_ids),panel())
                tracks=fresh;previous=gray;tally[len(found)]+=1;t+=1
        if expected>0 and t!=expected:raise ValueError(f"Only {t} of {expected} frames decoded")
        if best is not None:examples.append(best[1])
        if examples and not cv.imwrite(str(output/'candidate-review.png'),np.vstack(examples)):raise OSError("Preview write failed")
        print(t,'decoded. Patch-count histogram:',dict(sorted(tally.items())))
    finally:
        cap.release()

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    cv.setNumThreads(2)
    run(args.video,args.output)
