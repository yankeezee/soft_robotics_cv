package org.actuatorlab.vision;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import org.opencv.core.Point;

import java.io.*;
import java.util.ArrayList;
import java.util.concurrent.CancellationException;

final class Analysis {
    interface Progress { void update(int done,int total); }
    final ArrayList<Bench.Sample> samples=new ArrayList<>();
    final ArrayList<byte[]> previews=new ArrayList<>();
    final String name;
    int width,height,gridHeight,valid,marked;
    Point anchor;

    Analysis(String name){this.name=name;}

    private Bench decode(MediaMetadataRetriever video,long us) {
        if(Thread.currentThread().isInterrupted())throw new CancellationException();
        Bitmap bitmap=video.getScaledFrameAtTime(us,MediaMetadataRetriever.OPTION_CLOSEST,
                Math.min(width,1080),Math.min(height,1920));
        if(bitmap==null)return null;
        try {return new Bench(bitmap,width,height);}
        finally {bitmap.recycle();}
    }

    private int number(MediaMetadataRetriever video,int key){
        String s=video.extractMetadata(key);
        return s==null?0:Integer.parseInt(s);
    }

    void run(Context context,Uri uri,Progress progress) throws IOException {
        System.loadLibrary("opencv_java4");
        MediaMetadataRetriever video=new MediaMetadataRetriever();
        try {
            if(uri==null){
                try(AssetFileDescriptor fd=context.getAssets().openFd("bench-demo.mp4")){
                    video.setDataSource(fd.getFileDescriptor(),fd.getStartOffset(),fd.getLength());
                }
            }else video.setDataSource(context,uri);
            long duration=number(video,MediaMetadataRetriever.METADATA_KEY_DURATION)*1000L;
            int frames=number(video,MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT);
            width=number(video,MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH);
            height=number(video,MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT);
            if(number(video,MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)%180!=0){
                int tmp=width;width=height;height=tmp;
            }
            if(width<=0 || height<=0 || duration<=0)throw new IOException("Could not read the video metadata.");
            gridHeight=Bench.round(height*360.0/width);
            if(gridHeight<90 || gridHeight>1080)throw new IOException("Use a standard bench view without panoramic cropping.");
            long last=Math.max(0,duration-(frames>0?duration/frames:33000));
            int[] xs=new int[9],ys=new int[9];
            int hits=0,decoded=0;
            for(int i=0;i<9;i++){
                try(Bench frame=decode(video,last*i/8)){
                    if(frame!=null){
                        decoded++;
                        Point p=frame.mount();
                        if(p!=null){xs[hits]=(int)p.x;ys[hits++]=(int)p.y;}
                    }
                }
                progress.update(i+1,0);
            }
            if(decoded==0)throw new IOException("Could not decode the frames. Try an H.264 MP4 file.");
            if(hits<5)throw new IOException("Fixture not found. Keep the light shelf in the upper right of the frame with the actuator hanging near the center.");
            anchor=new Point((int)Bench.median(xs,hits),(int)Bench.median(ys,hits));
            int count=Math.min(180,1+(int)Math.ceil(last/250000.0));
            if(frames>0)count=Math.min(frames,count);
            Boolean compact=null;
            for(int i=0;i<count;i++){
                long us=last*i/Math.max(1,count-1);
                Bench.Sample sample;
                byte[] preview=null;
                try(Bench frame=decode(video,us)){
                    if(frame==null){
                        sample=new Bench.Sample();sample.status="decode_error";sample.us=us;
                    }else{
                        sample=frame.measure(anchor,us,compact);
                        if(compact==null && sample.contour!=null)compact=sample.compact;
                        Bitmap image=frame.preview();
                        try(ByteArrayOutputStream data=new ByteArrayOutputStream()){
                            image.compress(Bitmap.CompressFormat.JPEG,87,data);
                            preview=data.toByteArray();
                        }finally{image.recycle();}
                    }
                }
                samples.add(sample);previews.add(preview);
                if(sample.contour!=null)valid++;
                if(sample.points!=null)marked++;
                progress.update(i+1,count);
            }
            if(valid==0)throw new IOException("Fixture found, but the silhouette is unclear. Keep the entire light actuator visible against a green background.");
        }finally{video.release();}
    }

    void writeCsv(OutputStream out)throws IOException{
        try(Writer writer=new BufferedWriter(new OutputStreamWriter(out,"UTF-8"))){
            writer.write("sample,requested_s,status,four_marks,body_area_px2,body_width_px,body_height_px,distal_dx_px,distal_dy_px,orientation_deg,mask_iou,distal_sensitivity_px,TL_x_px,TL_y_px,TR_x_px,TR_y_px,BL_x_px,BL_y_px,BR_x_px,BR_y_px,top_span_px,bottom_span_px,left_span_px,right_span_px,mean_span_px\n");
            for(int i=0;i<samples.size();i++)writer.write(i+","+samples.get(i).csv()+"\n");
        }
    }
}
