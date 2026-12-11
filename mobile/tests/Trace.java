package org.actuatorlab.vision;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import org.opencv.core.Point;

/** Run the same Java geometry on the host with Python's mask and distance map. */
public class Trace {
    public static void main(String[] args) throws Exception {
        DataInputStream in = new DataInputStream(System.in);
        int w = in.readInt(), h = in.readInt(), top = in.readInt();
        Point tip = new Point(in.readDouble(),in.readDouble());
        byte[] mask = new byte[w*h];
        float[] distances = new float[w*h];
        in.readFully(mask);
        for (int i=0; i<distances.length; i++) distances[i]=in.readFloat();
        Centerline result = Centerline.trace(mask,distances,w,top,tip);
        DataOutputStream out = new DataOutputStream(System.out);
        for (Point[] path : new Point[][]{result.smooth,result.route}) {
            out.writeInt(path.length);
            for (Point p : path) { out.writeDouble(p.x); out.writeDouble(p.y); }
        }
        out.flush();
    }
}
