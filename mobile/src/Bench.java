package org.actuatorlab.vision;

import android.graphics.Bitmap;
import org.opencv.android.Utils;
import org.opencv.core.*;
import org.opencv.imgproc.Imgproc;
import java.util.*;

/** Mobile counterpart of tools/bench_shape.py. All detection coordinates are on a 360 px grid. */
final class Bench implements AutoCloseable {
    static final int W=360;
    final int h;
    final double sx, sy;
    final Mat src, rgb, sat, value;
    final ArrayList<Mat> mats=new ArrayList<>();

    // Native Mat data must be freed at the end of each sample, including early exits.
    private Mat own(Mat m) { mats.add(m); return m; }
    private Mat mat() { return own(new Mat()); }
    public void close() { for (Mat m:mats) m.release(); }

    Bench(Bitmap frame, int width, int height) {
        h=round((double)height*W/width);
        sx=width/(double)W; sy=height/(double)h;
        Mat rgba=mat();
        Utils.bitmapToMat(frame,rgba);
        src=mat();
        Imgproc.cvtColor(rgba,src,Imgproc.COLOR_RGBA2RGB);
        rgba.release();
        rgb=mat();
        Imgproc.resize(src,rgb,new Size(W,h),0,0,Imgproc.INTER_AREA);
        Mat hsv=mat();
        Imgproc.cvtColor(rgb,hsv,Imgproc.COLOR_RGB2HSV);
        sat=mat(); value=mat();
        Core.extractChannel(hsv,sat,1); Core.extractChannel(hsv,value,2);
    }

    static int round(double x) { return (int)Math.rint(x); }
    static double distance(Point a,Point b) { return Math.hypot(a.x-b.x,a.y-b.y); }
    static double median(int[] data,int n) {
        Arrays.sort(data,0,n);
        return (data[(n-1)/2]+data[n/2])*.5;
    }
    private Mat light(int limit,int min) {
        Mat a=mat(), b=mat();
        Core.compare(sat,new Scalar(limit),a,Core.CMP_LT);
        Core.compare(value,new Scalar(min),b,Core.CMP_GT);
        Core.bitwise_and(a,b,a);
        return a;
    }
    Point mount() {
        byte[] pale=new byte[W*h];
        light(55,115).get(0,0,pale);
        int start=round(.48*W), end=round(.93*W), length=0, best=3, y=-1;
        for(int i=(int)(.28*h)+1;i<.5*h;i++) {
            int n=0;
            for(int j=start;j<end;j++) if(pale[i*W+j]!=0)n++;
            length=n>.65*(end-start)?length+1:0;
            if(length>best){ best=length; y=i+9; }
        }
        if(y<0 || y+7>h)return null;
        int[] xs=new int[W];
        int n=0;
        for(int j=round(.38*W);j<round(.61*W);j++){
            int count=0;
            for(int i=y;i<y+7;i++) if(pale[i*W+j]!=0)count++;
            if(count>=3)xs[n++]=j;
        }
        return n<5?null:new Point((int)median(xs,n),y);
    }

    private List<MatOfPoint> contours(Mat m) {
        List<MatOfPoint> list=new ArrayList<>();
        Imgproc.findContours(m,list,mat(),Imgproc.RETR_EXTERNAL,Imgproc.CHAIN_APPROX_NONE);
        mats.addAll(list);
        return list;
    }
    private void morph(Mat m,int op,int type,int size) {
        Mat kernel=own(Imgproc.getStructuringElement(type,new Size(size,size)));
        Imgproc.morphologyEx(m,m,op,kernel);
    }
    private static class Body {
        Mat mask;
        MatOfPoint outline;
        Rect box;
        Point tip;
        int area;
    }
    private Body silhouette(Point anchor,int limit) {
        int x=(int)anchor.x,y=(int)anchor.y, l=round(.12*W),r=round(.92*W),b=round(.88*h);
        if(y+10>=b)return null;
        Mat fg=light(limit,100);
        Scalar zero=Scalar.all(0);
        own(fg.rowRange(0,y)).setTo(zero);
        own(fg.rowRange(b,h)).setTo(zero);
        own(fg.colRange(0,l)).setTo(zero);
        own(fg.colRange(r,W)).setTo(zero);
        own(fg.submat(y,y+10,0,x-38)).setTo(zero);
        own(fg.submat(y,y+10,x+38,W)).setTo(zero);
        morph(fg,Imgproc.MORPH_CLOSE,Imgproc.MORPH_ELLIPSE,5);
        morph(fg,Imgproc.MORPH_OPEN,Imgproc.MORPH_ELLIPSE,7);
        Body body=new Body();
        for(MatOfPoint c:contours(fg)){
            if(Imgproc.contourArea(c)<=180)continue;
            for(Point p:c.toArray()) if(p.y<=y+4 && Math.abs(p.x-x)<=15){
                if(body.outline!=null)return null;
                body.outline=c; break;
            }
        }
        if(body.outline==null)return null;
        Rect q=body.box=Imgproc.boundingRect(body.outline);
        if(q.x<=l || q.x+q.width>=r || q.y+q.height>=b || q.height<12)return null;
        body.mask=own(Mat.zeros(h,W,CvType.CV_8U));
        Imgproc.drawContours(body.mask,Collections.singletonList(body.outline),0,Scalar.all(255),-1);
        Mat points=mat();
        Core.findNonZero(body.mask,points);
        int n=body.area=points.rows();
        int[] xy=new int[2*n],radial=new int[n];
        points.get(0,0,xy);
        for(int i=0;i<n;i++){
            int dx=xy[2*i]-x,dy=xy[2*i+1]-y;
            radial[i]=dx*dx+dy*dy;
        }
        Arrays.sort(radial);
        int cutoff=radial[(int)Math.ceil(.975*(n-1))], k=0;
        int[] xs=new int[n],ys=new int[n];
        for(int i=0;i<n;i++){
            int dx=xy[2*i]-x,dy=xy[2*i+1]-y;
            if(dx*dx+dy*dy>=cutoff){xs[k]=xy[2*i];ys[k++]=xy[2*i+1];}
        }
        body.tip=new Point(median(xs,k),median(ys,k));
        return body;
    }

    private List<List<Point>> blobs(Mat gray,Mat inside,double threshold,int scale) {
        Mat dark=mat();
        Core.compare(gray,new Scalar(Math.ceil(threshold)),dark,Core.CMP_LT);
        Core.bitwise_and(dark,inside,dark);
        morph(dark,Imgproc.MORPH_CLOSE,Imgproc.MORPH_RECT,3);
        List<List<Point>> groups=new ArrayList<>();
        for(int i=0;i<4;i++)groups.add(new ArrayList<>());
        for(MatOfPoint c:contours(dark)){
            double a=Imgproc.contourArea(c)/(scale*scale);
            Rect r=Imgproc.boundingRect(c);
            double ratio=(double)r.width/r.height;
            if(a<=.00065 || a>=.034 || ratio<=.38 || ratio>=2.6 || Math.max(r.width,r.height)>=.27*scale)continue;
            double u=r.x+(r.width-1)*.5,v=r.y+(r.height-1)*.5;
            double nx=u/gray.cols()-.5,ny=v/gray.rows()-.5;
            if(Math.min(Math.abs(nx),Math.abs(ny))<.055 || Math.max(Math.abs(nx),Math.abs(ny))>.485)continue;
            groups.get((ny>0?2:0)+(nx>0?1:0)).add(new Point(u,v));
        }
        return groups;
    }

    // Detect marks in the higher resolution crop. Require one matching pair per quadrant.
    private Point[] marks(Body body) {
        Rect r=body.box;
        double ratio=(double)r.width/r.height;
        if(ratio<=.65 || ratio>=1.65)return null;
        double ax=src.cols()/(double)W,ay=src.rows()/(double)h;
        int l=round(r.x*ax),t=round(r.y*ay);
        Mat crop=own(src.submat(t,round((r.y+r.height)*ay),l,round((r.x+r.width)*ax)));
        Mat gray=mat(),inside=mat();
        Imgproc.cvtColor(crop,gray,Imgproc.COLOR_RGB2GRAY);
        Imgproc.resize(own(body.mask.submat(r)),inside,crop.size(),0,0,Imgproc.INTER_NEAREST);
        Imgproc.erode(inside,inside,own(Mat.ones(7,7,CvType.CV_8U)),new Point(-1,-1),1,Core.BORDER_CONSTANT,Scalar.all(0));
        int count=Core.countNonZero(inside);
        if(count<100)return null;
        int size=(int)gray.total(),scale=Math.min(gray.rows(),gray.cols());
        byte[] mask=new byte[size],pixels=new byte[size];
        int[] levels=new int[count];
        inside.get(0,0,mask);gray.get(0,0,pixels);
        for(int i=0,k=0;i<size;i++)if(mask[i]!=0)levels[k++]=pixels[i]&255;
        double threshold=Math.min(132,median(levels,count)-88);
        List<List<Point>> low=blobs(gray,inside,threshold-10,scale), high=blobs(gray,inside,threshold+4,scale);
        Point[] p=new Point[4];
        for(int i=0;i<4;i++){
            for(Point a:low.get(i))for(Point b:high.get(i))if(distance(a,b)<.045*scale){
                if(p[i]!=null)return null;
                p[i]=new Point(l+(a.x+b.x)*.5,t+(a.y+b.y)*.5);
            }
            if(p[i]==null)return null;
        }
        double min=Double.MAX_VALUE,max=0;
        for(int[] side:SIDES){
            double d=distance(p[side[0]],p[side[1]]);
            min=Math.min(min,d);max=Math.max(max,d);
        }
        if(min<.14*scale || max>2.9*min)return null;
        for(Point m:p){m.x*=sx/ax;m.y*=sy/ay;}
        return p;
    }
    static final int[][] SIDES={{0,1},{2,3},{0,2},{1,3}};

    // bench_shape.end_face: prefer the dark plate, then the base of a narrow outlet.
    private Point endFace(Body a) {
        int x=round(a.tip.x), y=round(a.tip.y);
        Rect roi=new Rect(Math.max(0,x-38), Math.max(0,y-38),
                Math.min(W,x+39)-Math.max(0,x-38), Math.min(h,y+39)-Math.max(0,y-38));
        Mat body=own(a.mask.submat(roi)), near=mat();
        Imgproc.dilate(body,near,own(Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE,new Size(11,11))),
                new Point(-1,-1),1,Core.BORDER_CONSTANT | Core.BORDER_ISOLATED,Scalar.all(0));
        int n=roi.width*roi.height;
        byte[] pixels=new byte[n*3], mask=new byte[n], dark=new byte[n];
        own(rgb.submat(roi)).get(0,0,pixels);
        body.get(0,0,mask);
        near.get(0,0,dark);
        int[] widths=new int[roi.height];
        for(int i=0;i<n;i++){
            if(mask[i]!=0)widths[i/roi.width]++;
            int r=pixels[3*i]&255, g=pixels[3*i+1]&255, b=pixels[3*i+2]&255;
            if(mask[i]!=0 || Math.max(r,Math.max(g,b))>=115 || g>b+3)dark[i]=0;
        }
        near.put(0,0,dark);
        morph(near,Imgproc.MORPH_CLOSE,Imgproc.MORPH_RECT,3);
        MatOfPoint largest=null;
        double best=-1;
        for(MatOfPoint c:contours(near)){
            double area=Imgproc.contourArea(c);
            if(area>best){best=area;largest=c;}
        }
        if(largest!=null){
            MatOfPoint2f points=new MatOfPoint2f(largest.toArray());
            own(points);
            RotatedRect plate=Imgproc.minAreaRect(points);
            double length=Math.max(plate.size.width,plate.size.height);
            double thickness=Math.min(plate.size.width,plate.size.height);
            if(length>=20 && length<=40 && thickness>=1 && thickness<.35*length)
                return new Point(roi.x+plate.center.x,roi.y+plate.center.y);
        }
        int broad=-1;
        for(int i=0;i<widths.length;i++)if(widths[i]>=14)broad=i;
        if(broad>=0){
            int[] xs=new int[n];
            int rows=0,count=0;
            for(int i=broad+1;i<widths.length;i++)if(widths[i]>=4 && widths[i]<=11){
                rows++;
                for(int j=0;j<roi.width;j++)if(mask[i*roi.width+j]!=0)xs[count++]=j;
            }
            if(rows>=3)return new Point(roi.x+median(xs,count),roi.y+broad);
        }
        return a.tip;
    }

    private Point[] centerline(Body a,Point anchor){
        Rect r=a.box;
        int x=r.x-1,y=r.y-1;
        Point end=endFace(a);
        Mat padded=mat(), clearance=mat();
        Core.copyMakeBorder(own(a.mask.submat(r)),padded,1,1,1,1,
                Core.BORDER_CONSTANT | Core.BORDER_ISOLATED,Scalar.all(0));
        Imgproc.distanceTransform(padded,clearance,Imgproc.DIST_L2,Imgproc.DIST_MASK_PRECISE);
        byte[] mask=new byte[(int)padded.total()];
        float[] distances=new float[mask.length];
        padded.get(0,0,mask);
        clearance.get(0,0,distances);
        Centerline axis=Centerline.trace(mask,distances,padded.cols(),(int)anchor.y-y,
                new Point(end.x-x,end.y-y));
        if(axis==null)return null;

        // Check all segments after rasterisation, retaining subpixel positions for display.
        Point[] rounded=new Point[axis.smooth.length];
        for(int i=0;i<rounded.length;i++){
            Point p=axis.smooth[i];
            rounded[i]=new Point(round(p.x),round(p.y));
        }
        MatOfPoint poly=new MatOfPoint(rounded);
        own(poly);
        Mat stroke=own(Mat.zeros(padded.size(),CvType.CV_8U));
        Imgproc.polylines(stroke,Collections.singletonList(poly),false,Scalar.all(255),1);
        Core.subtract(stroke,padded,stroke);
        Point[] path=Core.countNonZero(stroke)>0?axis.route:axis.smooth;
        for(Point p:path){p.x+=x;p.y+=y;}
        return path;
    }

    static class Sample {
        long us;
        String status="missing";
        double height=Double.NaN,width=Double.NaN,area=Double.NaN,iou=Double.NaN;
        double angle=Double.NaN,dx=Double.NaN,dy=Double.NaN,sensitivity=Double.NaN,span=Double.NaN;
        Point[] points;
        Point[] contour;
        Point[] axis;
        boolean compact;
        double metric(int index){return index==0?height:index==1?angle:index==2?area:span;}
        String csv(){
            StringBuilder b=new StringBuilder(String.format(Locale.US,"%.6f,%s,%d",us/1e6,status,points==null?0:1));
            for(double v:new double[]{area,width,height,dx,dy,angle,iou,sensitivity})
                b.append(',').append(Double.isNaN(v)?"":String.format(Locale.US,"%.4f",v));
            if(points==null)return b.append(",,,,,,,,,,,,,").toString();
            for(Point p:points)b.append(String.format(Locale.US,",%.2f,%.2f",p.x,p.y));
            for(int[] s:SIDES)b.append(String.format(Locale.US,",%.3f",distance(points[s[0]],points[s[1]])));
            return b.append(String.format(Locale.US,",%.3f",span)).toString();
        }
    }

    Sample measure(Point anchor,long us,Boolean compact) {
        Sample s=new Sample();s.us=us;
        Point fixture=mount();
        if(fixture==null || Math.abs(fixture.y-anchor.y)>5){s.status="fixture_uncertain";return s;}
        Body a=silhouette(anchor,42), b=silhouette(anchor,59);
        if(a==null || b==null)return s;
        Mat both=mat();
        Core.bitwise_and(a.mask,b.mask,both);
        int n=Core.countNonZero(both);
        double iou=(double)n/(a.area+b.area-n);
        if(iou<.75)return s;
        s.status="body";s.iou=iou;s.area=a.area*sx*sy;
        s.width=a.box.width*sx;s.height=a.box.height*sy;
        s.contour=a.outline.toArray();
        // A bent elongated specimen can have a nearly square bounding box mid-video.
        s.compact=compact!=null?compact:a.box.height<1.6*a.box.width;
        double error=distance(a.tip,b.tip);
        s.sensitivity=error*sx;
        if(error<=Math.max(3,.06*distance(anchor,a.tip))){
            s.axis=s.compact?new Point[]{anchor,a.tip}:centerline(a,anchor);
            double dx=a.tip.x-anchor.x,dy=a.tip.y-anchor.y;
            s.angle=Math.toDegrees(Math.atan2(dx,dy));
            s.dx=dx*sx;s.dy=dy*sy;
        }
        s.points=marks(a);
        if(s.points!=null){
            s.span=0;
            for(int[] side:SIDES)s.span+=distance(s.points[side[0]],s.points[side[1]])/4;
        }
        return s;
    }
    Bitmap preview(){
        Bitmap b=Bitmap.createBitmap(W,h,Bitmap.Config.ARGB_8888);
        Utils.matToBitmap(rgb,b);
        return b;
    }
}
