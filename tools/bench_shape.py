"""Visible actuators suspended below a light-colored fixture on the green bench."""
import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def resize(frame):
    h,w=frame.shape[:2]
    return cv.resize(frame,(360,round(h*360/w)),interpolation=cv.INTER_AREA)


def mount(frame):
    h,w=frame.shape[:2]
    hsv=cv.cvtColor(frame,cv.COLOR_BGR2HSV)
    pale=(hsv[:,:,1]<55)&(hsv[:,:,2]>115)
    shelf=pale[:,round(.48*w):round(.93*w)].mean(axis=1)
    rows=np.flatnonzero((shelf>.65)&(np.arange(h)>.28*h)&(np.arange(h)<.5*h))
    bands=np.split(rows,np.flatnonzero(np.diff(rows)>1)+1)
    bands=[b for b in bands if len(b)>=4]
    if not bands:return None
    y=int(max(bands,key=len)[-1]+9)
    col0=round(.38*w)
    strip=pale[y:y+7,col0:round(.61*w)].sum(axis=0)>=3
    xs=np.flatnonzero(strip)+col0
    if len(xs)<5:return None
    return int(np.median(xs)),y


def silhouette(frame,anchor,limit):
    x,y=anchor
    h,w=frame.shape[:2]
    hsv=cv.cvtColor(frame,cv.COLOR_BGR2HSV)
    # Opaque light rubber in front of the green backing. Exclude the fixture.
    fg=np.uint8((hsv[:,:,1]<limit)&(hsv[:,:,2]>100))
    fg[:y]=0
    fg[round(.88*h):]=0
    fg[:,:round(.12*w)]=0
    fg[:,round(.92*w):]=0
    fg[y:y+10,:max(0,x-38)]=0
    fg[y:y+10,x+38:]=0
    fg=cv.morphologyEx(fg,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))
    fg=cv.morphologyEx(fg,cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_ELLIPSE,(7,7)))
    cs,_=cv.findContours(fg,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)
    valid=[]
    for c in cs:
        pts=c[:,0]
        if cv.contourArea(c)>180 and np.any((pts[:,1]<=y+4)&(abs(pts[:,0]-x)<=15)):
            valid.append(c)
    if len(valid)!=1:return None
    c=valid[0]
    xx,yy,bw,bh=cv.boundingRect(c)
    if xx<=round(.12*w) or xx+bw>=round(.92*w) or yy+bh>=round(.88*h) or bh<12:return None
    mask=np.zeros(fg.shape,np.uint8)
    cv.drawContours(mask,[c],-1,1,-1)
    ys,xs=np.nonzero(mask)
    radial=np.hypot(xs-x,ys-y)
    end=radial>=np.quantile(radial,.975)
    tip=np.array([np.median(xs[end]),np.median(ys[end])])
    return mask,c,tip


def metrics(frame,anchor):
    strict=silhouette(frame,anchor,42)
    loose=silhouette(frame,anchor,59)
    if strict is None or loose is None:return None
    m,c,tip=strict
    m2,_,tip2=loose
    agreement=np.count_nonzero(m&m2)/np.count_nonzero(m|m2)
    if agreement<.75:return None
    x,y=anchor
    xx,yy,w,h=cv.boundingRect(c)
    a=float(m.sum())
    dx,dy=tip-[x,y]
    return dict(area=a,width=w,height=h,dx=dx,dy=dy,dist=np.hypot(dx,dy),
                angle=np.degrees(np.arctan2(dx,dy)),iou=agreement,
                tip_sensitivity=float(np.linalg.norm(tip-tip2))),m,c,tip

def end_face(frame, mask, tip):
    """Locate the centre of the end plate or the base of the narrow outlet."""
    # In the 360 px bench view the dark end plate is about 32 pixels wide.
    x, y = np.rint(tip).astype(int)
    left, top = max(0, x-38), max(0, y-38)
    roi = np.s_[top:y+39, left:x+39]
    body = mask[roi]
    blue, green, red = cv.split(frame[roi])
    near = cv.dilate(body, cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11)))
    # Shadows on the green grid are dark too, but have a stronger green channel.
    dark = (near > 0) & (body == 0) & (np.maximum(np.maximum(blue, green), red) < 115)
    dark &= green <= blue.astype(int) + 3
    plate = cv.morphologyEx(dark.astype(np.uint8), cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours = cv.findContours(plate, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    if contours:
        center, sides, _ = cv.minAreaRect(max(contours, key=cv.contourArea))
        length, thickness = max(sides), min(sides)
        if 20 <= length <= 40 and 1 <= thickness < .35 * length:
            return np.array(center) + [left, top]

    # The light outlet is narrower than the end face. Trace it back from
    # below to avoid including the lateral flange in the centre estimate.
    widths = body.sum(axis=1)
    broad = np.flatnonzero(widths >= 14)
    narrow = np.flatnonzero((widths >= 4) & (widths <= 11))
    if len(broad):
        neck = narrow[narrow > broad[-1]]
        if len(neck) >= 3:
            xs = np.nonzero(body[neck])[1]
            return np.array([left + np.median(xs), top + broad[-1]])
    return tip


def body_centerline(mask, contour, anchor, tip):
    """Estimate the projected axis of a hanging body from its silhouette."""
    x, y, w, h = cv.boundingRect(contour)
    body = np.pad(mask[y:y+h, x:x+w], 1)
    origin = np.array([x-1, y-1], dtype=np.int32)
    ys, xs = np.nonzero(body)
    points = np.column_stack((xs, ys)).astype(np.int32)
    # The fixture locates the attachment height. Its centre can be offset
    # horizontally from the actuator mounted beneath it.
    section = body[1:-1, 1:-1]
    left = section.argmax(axis=1)
    right = w - 1 - section[:, ::-1].argmax(axis=1)
    width = np.median(right - left + 1)
    top = int(np.clip(anchor[1] - y, 0, h-1))
    band = slice(top, min(h, top + max(3, round(.15 * width))))
    root_x = x + np.median((left[band] + right[band]) / 2)
    root = (root_x, y + top)
    start, end = [np.argmin(np.sum((points + origin - p)**2, axis=1)) for p in (root, tip)]
    clearance = cv.distanceTransform(body, cv.DIST_L2, cv.DIST_MASK_PRECISE)
    cost = 1 / (1 + clearance[ys, xs])**2
    labels = np.full(body.shape, -1, dtype=np.int32)
    labels[ys, xs] = np.arange(len(points))
    edges = []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
        adjacent = labels[ys+dy, xs+dx]
        a = np.flatnonzero(adjacent >= 0)
        b = adjacent[a]
        edges.append((a, b, (cost[a] + cost[b]) * (.5 * np.hypot(dx, dy))))
    a, b, weights = map(np.concatenate, zip(*edges))
    graph = coo_matrix((weights, (a, b)), shape=(len(points), len(points))).tocsr()
    distances, parents = dijkstra(graph, directed=False, indices=start, return_predecessors=True)
    if not np.isfinite(distances[end]):
        return None
    route = [end]
    while route[-1] != start:
        route.append(parents[route[-1]])
    path = points[route[::-1]]
    if len(path) < 3:
        return origin + path
    # Use the interior route only to orient the transverse sections. Their
    # midpoints follow both visible sides, including small local deflections.
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    stations = np.linspace(0, arc[-1], int(np.ceil(arc[-1])) + 1)
    seed = np.column_stack([np.interp(stations, arc, coord) for coord in path.T])
    tangent = gaussian_filter1d(seed, max(2, .20 * width), axis=0, order=1, mode='nearest')
    normals = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    offsets = np.arange(0, np.hypot(w, h) + 2, .5)
    rays = normals[:, None, :] * offsets[None, :, None]
    extents = []
    for sign in (-1, 1):
        samples = np.rint(seed[:, None, :] + sign * rays).astype(np.int32)
        inside = body[samples[:, :, 1].clip(0, h+1), samples[:, :, 0].clip(0, w+1)]
        extents.append(offsets[np.argmax(inside == 0, axis=1)])
    centers = seed + normals * ((extents[1] - extents[0]) / 2)[:, None]
    # Near the ends a transverse line can intersect the cap or a connector.
    # Interpolate these short sections to the measured attachment and tip.
    margin = min(.36 * width, .2 * arc[-1])
    interior = (stations >= margin) & (stations <= arc[-1] - margin)
    knots = np.r_[0, stations[interior], arc[-1]]
    locations = np.vstack((path[0], centers[interior], path[-1]))
    curve = np.column_stack([np.interp(stations, knots, coord) for coord in locations.T])
    # Odd reflection keeps both ends fixed while smoothing across several ribs.
    sigma = min(.36 * width, .10 * arc[-1])
    pad = int(np.ceil(4 * sigma))
    extended = np.pad(curve, ((pad, pad), (0, 0)), mode='reflect', reflect_type='odd')
    smooth = gaussian_filter1d(extended, sigma, axis=0)[pad:-pad]
    smooth[[0, -1]] = path[[0, -1]]
    stroke = np.zeros_like(body)
    cv.polylines(stroke, [np.rint(smooth).astype(np.int32)], False, 1)
    return origin + (path if np.any((stroke != 0) & (body == 0)) else smooth)


def draw_centerline(frame, path, scale=1, thickness=1):
    """Keep fractional coordinates until OpenCV rasterizes the line."""
    points = np.rint(path * scale * 16).astype(np.int32)
    cv.polylines(frame, [points], False, (255, 195, 70), thickness, cv.LINE_AA, shift=4)


def four_marks(frame,mask,contour,partial=False):
    # Work in source pixels inside the hanging body. Preserve detail of small dark marks.
    sx=frame.shape[1]/mask.shape[1]
    sy=frame.shape[0]/mask.shape[0]
    x,y,w,h=cv.boundingRect(contour)
    if not .65 < w/h < 1.65:return None
    left,top=round(x*sx),round(y*sy)
    right,bottom=round((x+w)*sx),round((y+h)*sy)
    crop=frame[top:bottom,left:right]
    gray=cv.cvtColor(crop,cv.COLOR_BGR2GRAY)
    inside=cv.resize(mask[y:y+h,x:x+w],(gray.shape[1],gray.shape[0]),interpolation=cv.INTER_NEAREST)
    inside=cv.erode(inside,np.ones((7,7),np.uint8),borderType=cv.BORDER_CONSTANT,borderValue=0)
    if inside.sum()<100:return None
    # Keep similarly located compact dark features across two intensity cuts.
    height,width=gray.shape
    scale=min(width,height)
    median=float(np.median(gray[inside>0]))
    threshold=min(132.,median-88.)
    def detect(level):
        binary=np.uint8((gray<level)&(inside>0))
        binary=cv.morphologyEx(binary,cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
        blobs,_=cv.findContours(binary,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        result=[]
        for blob in blobs:
            a=cv.contourArea(blob)
            bx,by,bw,bh=cv.boundingRect(blob)
            if not (.00065*scale**2<a<.034*scale**2 and .38<bw/bh<2.6 and max(bw,bh)<.27*scale):continue
            u,v=bx+(bw-1)/2,by+(bh-1)/2
            nx,ny=u/width-.5,v/height-.5
            if min(abs(nx),abs(ny))<.055 or max(abs(nx),abs(ny))>.485:continue
            quadrant=(2 if ny>0 else 0)+(1 if nx>0 else 0)
            result.append((quadrant,np.array([u,v]),a))
        return result
    low,high=detect(threshold-10),detect(threshold+4)
    points=[]
    for q in range(4):
        pairs=[(p1+p2)/2 for q1,p1,_ in low for q2,p2,_ in high
               if q1==q2==q and np.linalg.norm(p1-p2)<.045*scale]
        if len(pairs)==1:
            points.append(pairs[0]+[left,top])
        elif partial:
            points.append([np.nan,np.nan])
        else:
            return None
    pts=np.array(points)
    if partial:return pts
    sides=np.array([np.linalg.norm(pts[a]-pts[b]) for a,b in [(0,1),(2,3),(0,2),(1,3)]])
    if sides.min()<.14*scale or sides.max()/sides.min()>2.9:return None
    return pts
