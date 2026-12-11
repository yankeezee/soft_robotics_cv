package org.actuatorlab.vision;

import android.app.*;
import android.content.*;
import android.database.Cursor;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.*;
import android.provider.OpenableColumns;
import android.text.TextUtils;
import android.util.Log;
import android.view.*;
import android.widget.*;
import java.io.*;
import java.util.*;
import java.util.concurrent.*;
import org.opencv.core.Point;

public class MainActivity extends Activity {
    static final int PAPER=0xfff2f6f7,INK=0xff102b34,MUTED=0xff526c75,TEAL=0xff006e61,
            MINT=0xff63f0c1,WHITE=0xffffffff,LINE=0xffdce7e8,SOFT=0xffdef5ec;
    static final String[] LABEL={"Height","Angle","Area","Markers"};
    static final String[] UNIT={"px","°","px²","px"};
    final Handler handler=new Handler(Looper.getMainLooper());
    final ExecutorService worker=Executors.newSingleThreadExecutor();
    Future<?> job;
    int generation,index,metric;
    LinearLayout page;
    Analysis data;
    TextView[] values,tabs;
    TextView time,quality,range,play;
    SeekBar seek;
    ImageView photo;
    Graph graph;
    boolean overlay=true,playing,fullFrame;
    Rect crop;
    float density;
    int dp(float v){return Math.round(v*density);}
    static String fmt(String s,Object... v){return String.format(Locale.US,s,v);}
    static String number(double n,int decimals){
        if(!Double.isFinite(n))return "—";
        return fmt("%."+decimals+"f",n);
    }
    static String stamp(long us){long ds=Math.round(us/100000.0);return fmt("%02d:%02d.%d",ds/600,ds/10%60,ds%10);}

    @Override public void onCreate(Bundle b){
        super.onCreate(b);
        density=getResources().getDisplayMetrics().density;
        getWindow().setStatusBarColor(PAPER);
        getWindow().setNavigationBarColor(PAPER);
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR|View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR);
        Uri uri=getIntent().getData();
        if(Intent.ACTION_VIEW.equals(getIntent().getAction()) && uri!=null && "content".equals(uri.getScheme()))start(uri);
        else home(null);
    }
    @Override protected void onPause(){super.onPause();stopPlay();}
    @Override protected void onDestroy(){cancel();worker.shutdownNow();super.onDestroy();}
    @Override public void onBackPressed(){if(data!=null || job!=null)home(null);else super.onBackPressed();}
    void cancel(){
        generation++;stopPlay();
        if(job!=null)job.cancel(true);
        job=null;
        getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }
    GradientDrawable bg(int color,int radius){
        GradientDrawable d=new GradientDrawable();d.setColor(color);d.setCornerRadius(dp(radius));return d;
    }
    LinearLayout column(){LinearLayout l=new LinearLayout(this);l.setOrientation(LinearLayout.VERTICAL);return l;}
    LinearLayout row(){LinearLayout l=new LinearLayout(this);l.setGravity(Gravity.CENTER_VERTICAL);return l;}
    void add(LinearLayout box,View v,int h,int top){
        LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-1,h<0?h:dp(h));
        lp.topMargin=dp(top);box.addView(v,lp);
    }
    void flex(LinearLayout box,View v,float weight,int h,int left){
        LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(0,h<0?h:dp(h),weight);
        lp.leftMargin=dp(left);box.addView(v,lp);
    }
    TextView label(String t,int size,int color,boolean bold){
        TextView v=new TextView(this);v.setText(t);v.setTextSize(size);v.setTextColor(color);
        v.setTypeface(Typeface.create(bold?"sans-serif-medium":"sans-serif",Typeface.NORMAL));
        v.setGravity(Gravity.CENTER_VERTICAL);v.setIncludeFontPadding(false);return v;
    }
    TextView action(String t,boolean primary,View.OnClickListener click){
        TextView v=label(t,15,primary?WHITE:TEAL,true);
        v.setGravity(Gravity.CENTER);v.setBackground(bg(primary?TEAL:WHITE,15));
        v.setOnClickListener(click);v.setFocusable(true);
        android.util.TypedValue out=new android.util.TypedValue();
        getTheme().resolveAttribute(android.R.attr.selectableItemBackground,out,true);
        v.setForeground(getDrawable(out.resourceId));return v;
    }
    void screen(boolean results){
        ScrollView scroll=new ScrollView(this);scroll.setBackgroundColor(PAPER);
        page=column();page.setPadding(dp(20),dp(15),dp(20),dp(22));
        scroll.addView(page,new ScrollView.LayoutParams(-1,-2));setContentView(scroll);
        LinearLayout head=row();add(page,head,36,0);
        ImageView logo=new ImageView(this);
        logo.setImageResource(getApplicationInfo().icon);logo.setBackground(bg(INK,10));logo.setClipToOutline(true);
        head.addView(logo,dp(34),dp(34));
        flex(head,label("ActuatorLab CV",19,INK,true),1,-2,10);
        if(results){
            TextView next=action("New video",false,v->pick());next.setTextSize(13);
            head.addView(next,dp(106),dp(36));
        }else{
            TextView badge=label("●  Offline",12,TEAL,true);badge.setGravity(Gravity.CENTER);
            badge.setBackground(bg(SOFT,16));head.addView(badge,dp(84),dp(28));
        }
    }
    void home(String error){
        cancel();data=null;
        if(photo!=null)photo.setImageDrawable(null);
        screen(false);
        add(page,new Diagram(),186,25);
        add(page,label("Measure deformation",27,INK,true),-2,24);
        TextView intro=label("Choose a bench video to trace the actuator and measure how its shape changes over time.",16,MUTED,false);
        intro.setLineSpacing(dp(3),1);add(page,intro,-2,10);
        if(error!=null){
            TextView message=label(error,15,0xff893e17,true);
            message.setPadding(dp(14),dp(12),dp(14),dp(12));message.setBackground(bg(0xffffebda,14));add(page,message,-2,16);
        }
        add(page,action("Choose video",true,v->pick()),54,22);
        add(page,action("Run demo  ·  8 s",false,v->start(null)),52,10);
        add(page,label("Recording tips",16,INK,true),-2,24);
        TextView tip=label("Keep the camera still. Use a green background and a light fixture on the right, with the actuator hanging near the center. For spacing measurements, add four dark markers.",14,MUTED,false);
        tip.setLineSpacing(dp(3),1);add(page,tip,-2,7);
    }

    void pick(){
        Intent i=new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("video/*").addCategory(Intent.CATEGORY_OPENABLE);
        i.putExtra(Intent.EXTRA_LOCAL_ONLY,true);
        try{startActivityForResult(i,1);}catch(ActivityNotFoundException e){toast("No file picker available");}
    }
    void toast(String text){Toast.makeText(this,text,Toast.LENGTH_LONG).show();}
    @Override protected void onActivityResult(int request,int result,Intent i){
        super.onActivityResult(request,result,i);
        if(result!=RESULT_OK || i==null || i.getData()==null)return;
        Uri uri=i.getData();
        if(request==1)start(uri);
        if(request==2 && data!=null){
            Analysis saved=data;
            worker.submit(()->{
                try(OutputStream out=getContentResolver().openOutputStream(uri,"wt")){
                    if(out==null)throw new IOException();
                    saved.writeCsv(out);
                    runOnUiThread(()->toast("CSV saved"));
                }catch(Exception e){runOnUiThread(()->toast("Could not save CSV"));}
            });
        }
    }
    String name(Uri uri){
        if(uri==null)return "Demo  ·  synthetic actuator";
        try(Cursor c=getContentResolver().query(uri,new String[]{OpenableColumns.DISPLAY_NAME},null,null,null)){
            if(c!=null && c.moveToFirst() && !c.isNull(0))return c.getString(0);
        }catch(RuntimeException ignored){}
        return "Bench recording";
    }
    void start(Uri uri){
        cancel();data=null;
        if(photo!=null)photo.setImageDrawable(null);
        int token=generation;
        screen(false);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        add(page,new Diagram(),186,24);
        TextView title=label("Locating the fixture",25,INK,true);add(page,title,-2,24);
        TextView counter=label("Opening video…",16,MUTED,false);add(page,counter,-2,12);
        ProgressBar progress=new ProgressBar(this,null,android.R.attr.progressBarStyleHorizontal);
        progress.setProgressTintList(android.content.res.ColorStateList.valueOf(TEAL));
        add(page,progress,14,12);
        add(page,action("Cancel",false,v->home(null)),50,20);
        job=worker.submit(()->{
            Analysis a=new Analysis(name(uri));
            try{
                a.run(this,uri,(n,total)->runOnUiThread(()->{
                    if(token!=generation)return;
                    title.setText(total==0?"Locating the fixture":"Measuring shape");
                    counter.setText(total==0?"Frames checked  "+n+" / 9":"Frames processed  "+n+" / "+total);
                    progress.setMax(total==0?9:total);progress.setProgress(n);
                }));
                runOnUiThread(()->{
                    if(token!=generation)return;
                    cancel();data=a;results();
                });
            }catch(CancellationException ignored){}
            catch(Exception|LinkageError e){
                Log.e("ActuatorLab","Analysis failed",e);
                String message=e instanceof IOException && e.getMessage()!=null?e.getMessage():
                    "Could not open this video. Try an H.264 MP4 file.";
                runOnUiThread(()->{if(token==generation)home(message);});
            }
        });
    }

    // Keep a fixed field of view so the displayed motion is relative to the fixture.
    Rect focusBox(){
        int left=360,right=0,top=data.gridHeight,bottom=0;
        for(Bench.Sample s:data.samples)if(s.contour!=null)for(Point p:s.contour){
            left=Math.min(left,(int)p.x);right=Math.max(right,(int)p.x);
            top=Math.min(top,(int)p.y);bottom=Math.max(bottom,(int)p.y);
        }
        int w=Math.min(360,Math.max(112,Math.max(right-left+42,(bottom-top+64)*5/7)));
        int h=Math.min(data.gridHeight,Math.max(bottom-top+64,w*7/5));
        int x=Math.max(0,Math.min(360-w,(left+right-w)/2));
        int y=Math.max(0,Math.min(data.gridHeight-h,(top+bottom-h)/2-5));
        return new Rect(x,y,x+w,y+h);
    }
    void results(){
        screen(true);overlay=true;fullFrame=false;crop=focusBox();index=metric=0;
        TextView filename=label(data.name,15,INK,true);
        filename.setSingleLine();filename.setEllipsize(TextUtils.TruncateAt.MIDDLE);add(page,filename,23,14);
        add(page,label(fmt("%d × %d   ·   Body %d/%d   ·   4 markers %d/%d",data.width,data.height,data.valid,data.samples.size(),data.marked,data.samples.size()),12,MUTED,false),-2,3);
        LinearLayout main=row();add(page,main,241,13);
        photo=new ImageView(this);photo.setScaleType(ImageView.ScaleType.FIT_CENTER);
        photo.setBackground(bg(INK,14));photo.setClipToOutline(true);
        photo.setContentDescription("Show or hide overlay");
        photo.setOnClickListener(v->{overlay=!overlay;show(index);});
        photo.setOnLongClickListener(v->{fullFrame=!fullFrame;show(index);return true;});
        flex(main,photo,1,-1,0);
        LinearLayout info=column();flex(main,info,1.08f,-1,12);
        values=new TextView[4];
        for(int i=0;i<4;i++){
            LinearLayout cell=column();cell.setGravity(Gravity.CENTER_VERTICAL);
            cell.setPadding(dp(12),0,dp(6),0);cell.setBackground(bg(WHITE,12));
            add(info,cell,55,i==0?0:7);
            add(cell,label(i==3?"Marker spacing":LABEL[i],12,MUTED,false),-2,0);
            values[i]=label("—",18,INK,true);
            values[i].setSingleLine();values[i].setAutoSizeTextTypeUniformWithConfiguration(11,18,1,android.util.TypedValue.COMPLEX_UNIT_SP);
            add(cell,values[i],24,1);
            final int m=i;cell.setOnClickListener(v->selectMetric(m));
        }
        quality=label("",12,TEAL,true);add(page,quality,-2,7);
        LinearLayout controls=row();add(page,controls,40,5);
        play=action("▶",true,v->{if(playing)stopPlay();else{if(index==data.samples.size()-1)show(0);playing=true;play.setText("Ⅱ");handler.postDelayed(tick,220);}});
        play.setContentDescription("Play or pause samples");controls.addView(play,dp(44),dp(38));
        seek=new SeekBar(this);seek.setMax(data.samples.size()-1);
        seek.setThumbTintList(android.content.res.ColorStateList.valueOf(TEAL));
        seek.setProgressTintList(android.content.res.ColorStateList.valueOf(TEAL));
        seek.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener(){
            public void onProgressChanged(SeekBar s,int i,boolean user){if(user)show(i);}
            public void onStartTrackingTouch(SeekBar s){stopPlay();}
            public void onStopTrackingTouch(SeekBar s){}
        });
        flex(controls,seek,1,-1,0);
        time=label("",14,INK,true);controls.addView(time);
        LinearLayout choices=row();add(page,choices,36,10);tabs=new TextView[4];
        for(int i=0;i<4;i++){
            final int m=i;tabs[i]=action(LABEL[i],false,v->selectMetric(m));tabs[i].setTextSize(13);
            flex(choices,tabs[i],1,-1,i==0?0:4);
        }
        graph=new Graph();add(page,graph,103,7);
        range=label("",13,MUTED,false);add(page,range,-2,4);
        add(page,action("Save CSV",true,v->{
            Intent i=new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("text/csv");
            i.putExtra(Intent.EXTRA_TITLE,"actuator-"+System.currentTimeMillis()+".csv");
            try{startActivityForResult(i,2);}catch(ActivityNotFoundException e){toast("No file picker available");}
        }),48,13);
        TextView note=label("Tap the frame to toggle the overlay. Hold to see the full frame. Changes are relative to the first valid measurement. Angle is measured from vertical. Marker spacing is the mean of the four side lengths. Gaps indicate unreliable measurements. Times are requests for the nearest frame.",13,MUTED,false);
        note.setLineSpacing(dp(2),1);add(page,note,-2,13);
        while(data.samples.get(index).contour==null)index++;
        selectMetric(0);show(index);
    }
    void selectMetric(int m){
        metric=m;
        for(int i=0;i<4;i++){
            tabs[i].setBackground(bg(i==m?INK:WHITE,12));
            tabs[i].setTextColor(i==m?WHITE:MUTED);
        }
        graph.update();
        graph.summary();
    }
    final Runnable tick=new Runnable(){
        public void run(){
            if(!playing || data==null)return;
            if(index>=data.samples.size()-1){stopPlay();return;}
            show(index+1);handler.postDelayed(this,220);
        }
    };
    void stopPlay(){playing=false;handler.removeCallbacks(tick);if(play!=null)play.setText("▶");}
    void show(int i){
        index=i;
        Bench.Sample s=data.samples.get(i);
        time.setText(stamp(s.us));seek.setProgress(i);
        for(int k=0;k<4;k++){
            double n=s.metric(k);
            values[k].setText(Double.isFinite(n)?number(n,k==2?0:1)+(k==1?"":" ")+UNIT[k]:"—");
        }
        quality.setText(s.contour==null?"No silhouette detected":
            (overlay?"Overlay on":"Overlay off")+"    ·    Mask overlap "+number(s.iou*100,1)+" %");
        byte[] raw=data.previews.get(i);
        if(raw==null)photo.setImageDrawable(null);
        else{
            BitmapFactory.Options opts=new BitmapFactory.Options();opts.inMutable=true;
            Bitmap b=BitmapFactory.decodeByteArray(raw,0,raw.length,opts);
            if(overlay && s.contour!=null)drawOverlay(b,s);
            photo.setImageBitmap(fullFrame?b:Bitmap.createBitmap(b,crop.left,crop.top,crop.width(),crop.height()));
        }
        graph.summary();
        graph.invalidate();
    }

    void drawOverlay(Bitmap b,Bench.Sample s){
        Canvas c=new Canvas(b);Paint p=new Paint(Paint.ANTI_ALIAS_FLAG);
        p.setStrokeWidth(2.4f);p.setStyle(Paint.Style.STROKE);p.setColor(0xffffb332);
        Path path=new Path();
        for(int i=0;i<s.contour.length;i++){
            Point q=s.contour[i];
            if(i==0)path.moveTo((float)q.x,(float)q.y);else path.lineTo((float)q.x,(float)q.y);
        }
        path.close();c.drawPath(path,p);
        if(s.axis!=null){
            p.setColor(0xff0085ff);p.setStrokeWidth(3);
            p.setStrokeJoin(Paint.Join.ROUND);
            Point start=s.axis[0],end=s.axis[s.axis.length-1];
            path.reset();
            path.moveTo((float)start.x,(float)start.y);
            for(int i=1;i<s.axis.length;i++)path.lineTo((float)s.axis[i].x,(float)s.axis[i].y);
            c.drawPath(path,p);
            p.setStyle(Paint.Style.FILL);
            c.drawCircle((float)start.x,(float)start.y,4,p);
            c.drawCircle((float)end.x,(float)end.y,4,p);
        }
        if(s.points!=null){
            p.setColor(0xffce157d);p.setStrokeWidth(2);
            float sx=360f/data.width,sy=(float)data.gridHeight/data.height;
            for(int[] edge:Bench.SIDES){
                Point a=s.points[edge[0]],d=s.points[edge[1]];
                c.drawLine((float)a.x*sx,(float)a.y*sy,(float)d.x*sx,(float)d.y*sy,p);
            }
            p.setStyle(Paint.Style.FILL);
            for(Point a:s.points)c.drawCircle((float)a.x*sx,(float)a.y*sy,3,p);
        }
    }

    class Graph extends View {
        double min,max,first;
        int n;
        Graph(){super(MainActivity.this);setBackground(bg(WHITE,14));}
        void update(){
            min=Double.POSITIVE_INFINITY;max=Double.NEGATIVE_INFINITY;n=0;
            for(Bench.Sample s:data.samples){
                double v=s.metric(metric);if(!Double.isFinite(v))continue;
                if(n++==0)first=v;
                min=Math.min(v,min);max=Math.max(v,max);
            }
            invalidate();
        }
        void summary(){
            if(n==0){range.setText("No reliable measurements for this metric");return;}
            double current=data.samples.get(index).metric(metric);
            double delta=metric==1?current-first:100*(current/first-1);
            String change=Double.isFinite(delta)?(delta>0?"+":"")+number(delta,1)+(metric==1?"°":" %"):"—";
            range.setText("Min "+number(min,1)+"   ·   Max "+number(max,1)+" "+UNIT[metric]+"   ·   Δ "+change);
        }
        float x(int i){return dp(14)+(getWidth()-dp(28))*(float)i/Math.max(1,data.samples.size()-1);}
        @Override public boolean onTouchEvent(MotionEvent e){
            if(e.getAction()==MotionEvent.ACTION_DOWN || e.getAction()==MotionEvent.ACTION_MOVE){
                stopPlay();float fraction=(e.getX()-dp(14))/(getWidth()-dp(28));
                show(Math.round(Math.min(1,Math.max(0,fraction))*(data.samples.size()-1)));
            }
            return true;
        }
        protected void onDraw(Canvas c){
            Paint p=new Paint(Paint.ANTI_ALIAS_FLAG);p.setTextSize(dp(11));p.setColor(MUTED);
            int end=data.samples.size()-1;
            c.drawText("0 s",dp(12),getHeight()-dp(8),p);
            p.setTextAlign(Paint.Align.RIGHT);
            c.drawText(number(data.samples.get(end).us/1e6,1)+" s",getWidth()-dp(12),getHeight()-dp(8),p);
            if(n==0)return;
            int base=getHeight()-dp(25),top=dp(14);
            p.setColor(LINE);p.setStrokeWidth(dp(1));
            for(int j=0;j<3;j++)c.drawLine(x(0),top+(base-top)*j/2f,x(end),top+(base-top)*j/2f,p);
            p.setColor(0xff85b0ae);c.drawLine(x(index),dp(6),x(index),base+dp(5),p);
            float lastY=Float.NaN;
            p.setColor(TEAL);p.setStrokeWidth(dp(2));p.setStrokeCap(Paint.Cap.ROUND);
            for(int i=0;i<=end;i++){
                double v=data.samples.get(i).metric(metric);
                if(!Double.isFinite(v)){lastY=Float.NaN;continue;}
                float y=base-(base-top)*(max==min?.5f:(float)((v-min)/(max-min)));
                if(Float.isFinite(lastY))c.drawLine(x(i-1),lastY,x(i),y,p);
                c.drawCircle(x(i),y,dp(i==index?4:1),p);lastY=y;
            }
        }
    }

    class Diagram extends View {
        Diagram(){super(MainActivity.this);setBackground(bg(INK,20));setClipToOutline(true);}
        protected void onDraw(Canvas c){
            c.scale(getWidth()/350f,getHeight()/186f);
            Paint p=new Paint(Paint.ANTI_ALIAS_FLAG);p.setColor(0xff24434b);
            for(int i=0;i<350;i+=16)for(int j=0;j<186;j+=16)c.drawCircle(i+7,j+8,1,p);
            p.setColor(0xffa6c4ca);p.setTextSize(11);p.setLetterSpacing(.08f);
            c.drawText("OUTLINE",22,26,p);c.drawText("HEIGHT",190,26,p);
            p.setColor(0xff87a2a9);c.drawRoundRect(37,44,138,52,3,3,p);
            p.setColor(0xffd9ecee);c.drawRoundRect(70,50,100,61,3,3,p);
            for(int i=0;i<7;i++){
                float y=59+i*12,x=84+i*i*.62f;
                p.setColor(0xff83a7ae);c.drawRoundRect(x-13,y,x+13,y+16,4,4,p);
                p.setColor(0xffe6f4f3);c.drawRoundRect(x-20,y,x+20,y+9,4,4,p);
            }
            p.setStrokeWidth(2);p.setColor(0xff039784);p.setStyle(Paint.Style.STROKE);
            Path axis=new Path();axis.moveTo(84,56);axis.quadTo(84,113,107,146);c.drawPath(axis,p);
            p.setColor(MINT);p.setStyle(Paint.Style.FILL);c.drawCircle(84,56,4,p);c.drawCircle(107,146,4,p);
            p.setStrokeWidth(1);c.drawLine(146,56,146,146,p);c.drawLine(141,56,151,56,p);c.drawLine(141,146,151,146,p);
            p.setColor(0xff45656e);
            for(int i=0;i<4;i++)c.drawLine(190,55+30*i,329,55+30*i,p);
            p.setStyle(Paint.Style.STROKE);p.setColor(MINT);p.setStrokeWidth(2.5f);
            Path curve=new Path();curve.moveTo(190,138);
            for(int i=0;i<2;i++){
                int x=190+68*i;
                curve.cubicTo(x+18,138,x+12,63,x+29,63);
                curve.cubicTo(x+48,63,x+40,138,x+68,138);
            }
            c.drawPath(curve,p);p.setStyle(Paint.Style.FILL);c.drawCircle(287,63,4,p);
        }
    }
}
