package org.actuatorlab.vision;

import java.util.Arrays;
import java.util.PriorityQueue;
import org.opencv.core.Point;

/** Geometry of bench_shape.body_centerline on a cropped mask with a one-pixel zero border. */
final class Centerline {
    final Point[] route, smooth;

    private Centerline(Point[] route, Point[] smooth) {
        this.route = route;
        this.smooth = smooth;
    }

    private static double median(int[] values) {
        Arrays.sort(values);
        return (values[(values.length-1)/2] + values[values.length/2]) * .5;
    }

    static Centerline trace(byte[] mask, float[] clearance, int stride, int top, Point tip) {
        int rows = mask.length / stride - 2;
        int[] widths = new int[rows], mids = new int[rows];
        for (int y = 1; y <= rows; y++) {
            int left = 1, right = stride - 2;
            while (left <= right && mask[y*stride+left] == 0) left++;
            if (left > right) return null;
            while (mask[y*stride+right] == 0) right--;
            widths[y-1] = right-left+1;
            mids[y-1] = left+right;
        }
        double width = median(widths);
        top = Math.min(rows, Math.max(1, top));
        int band = Math.max(3, (int)Math.rint(.15*width));
        double rootX = median(Arrays.copyOfRange(mids, top-1, Math.min(rows, top-1+band))) / 2;
        int start = nearest(mask, stride, rootX, top);
        int end = nearest(mask, stride, tip.x, tip.y);
        Point[] path = shortestPath(mask, clearance, stride, start, end);
        if (path == null) return null;
        if (path.length < 3) return new Centerline(path, path);

        // Equal arc-length stations keep diagonal and horizontal steps on the same scale.
        double[] arc = new double[path.length];
        for (int i = 1; i < path.length; i++) {
            arc[i] = arc[i-1] + Math.hypot(path[i].x-path[i-1].x, path[i].y-path[i-1].y);
        }
        double length = arc[arc.length-1];
        int last = (int)Math.ceil(length);
        Point[] seed = new Point[last+1];
        for (int i = 0, j = 1; i <= last; i++) {
            double s = length * i / last;
            while (j < arc.length-1 && arc[j] < s) j++;
            seed[i] = mix(path[j-1], path[j], (s-arc[j-1])/(arc[j]-arc[j-1]));
        }

        // The graph path only orients the sections. Recenter between the two visible sides.
        double margin = Math.min(.36*width, .20*length);
        int skip = (int)Math.ceil(margin*last/length);
        Point[] curve = new Point[last+1];
        double[] derivative = kernel(Math.max(2, .20*width), true);
        for (int i = skip; i <= last-skip; i++) {
            double tx = 0, ty = 0;
            for (int j = 1; j < derivative.length; j++) {
                Point a = seed[Math.max(0,i-j)], b = seed[Math.min(last,i+j)];
                tx += derivative[j]*(b.x-a.x);
                ty += derivative[j]*(b.y-a.y);
            }
            double norm = Math.max(1e-8, Math.hypot(tx, ty));
            double nx = -ty/norm, ny = tx/norm;
            Point p = seed[i];
            double shift = (extent(mask,stride,p,nx,ny) - extent(mask,stride,p,-nx,-ny)) / 2;
            curve[i] = new Point(p.x+nx*shift, p.y+ny*shift);
        }
        for (int i = 0; i < skip; i++) {
            curve[i] = mix(path[0], curve[skip], (double)i/skip);
            curve[last-i] = mix(path[path.length-1], curve[last-skip], (double)i/skip);
        }

        // Odd reflection around each endpoint preserves the measured ends during smoothing.
        double[] weights = kernel(Math.min(.36*width, .10*length), false);
        Point[] smooth = new Point[last+1];
        smooth[0] = curve[0];
        smooth[last] = curve[last];
        for (int i = 1; i < last; i++) {
            double x = 0, y = 0;
            for (int j = 1-weights.length; j < weights.length; j++) {
                int k = i+j;
                Point p = curve[k < 0 ? -k : k > last ? 2*last-k : k];
                double w = weights[Math.abs(j)];
                if (k < 0 || k > last) {
                    Point edge = curve[k < 0 ? 0 : last];
                    x += w*(2*edge.x-p.x);
                    y += w*(2*edge.y-p.y);
                } else {
                    x += w*p.x;
                    y += w*p.y;
                }
            }
            smooth[i] = new Point(x,y);
        }
        return new Centerline(path, smooth);
    }

    private static Point mix(Point a, Point b, double t) {
        return new Point(a.x+(b.x-a.x)*t, a.y+(b.y-a.y)*t);
    }

    private static double[] kernel(double sigma, boolean derivative) {
        int radius = (int)(4*sigma+.5);
        double[] w = new double[radius+1];
        double sum = 0;
        for (int i = 0; i <= radius; i++) {
            w[i] = Math.exp(-.5*i*i/(sigma*sigma));
            sum += i == 0 ? w[i] : 2*w[i];
        }
        for (int i = 0; i <= radius; i++) w[i] *= (derivative ? i/(sigma*sigma) : 1)/sum;
        return w;
    }

    private static double extent(byte[] mask, int stride, Point p, double dx, double dy) {
        int height = mask.length/stride;
        for (double d = 0; d < stride+height; d += .5) {
            int x = (int)Math.rint(p.x+d*dx), y = (int)Math.rint(p.y+d*dy);
            if (x < 0 || x >= stride || y < 0 || y >= height || mask[y*stride+x] == 0) return d;
        }
        return 0;
    }

    private static int nearest(byte[] mask, int stride, double x, double y) {
        int index = -1;
        double best = Double.POSITIVE_INFINITY;
        for (int i = 0; i < mask.length; i++) if (mask[i] != 0) {
            double dx = i%stride-x, dy = i/stride-y;
            double d = dx*dx+dy*dy;
            if (d < best) { best = d; index = i; }
        }
        return index;
    }

    private static final class Node implements Comparable<Node> {
        final int pixel;
        final double distance;
        Node(int pixel, double distance) { this.pixel=pixel; this.distance=distance; }
        public int compareTo(Node other) {
            int cmp = Double.compare(distance, other.distance);
            return cmp != 0 ? cmp : Integer.compare(pixel, other.pixel);
        }
    }

    // Dijkstra on the implicit 8-neighbour graph, penalising pixels near a boundary.
    private static Point[] shortestPath(byte[] mask, float[] clearance, int w, int start, int end) {
        int[] offsets = {-w,-1,1,w,-w-1,-w+1,w-1,w+1};
        int[] parent = new int[mask.length];
        double[] dist = new double[mask.length];
        Arrays.fill(dist, Double.POSITIVE_INFINITY);
        for (int i = 0; i < mask.length; i++) {
            float d = 1 + clearance[i];
            clearance[i] = 1/(d*d);
        }
        PriorityQueue<Node> queue = new PriorityQueue<>();
        dist[start] = 0;
        queue.add(new Node(start,0));
        while (!queue.isEmpty()) {
            Node u = queue.poll();
            int p = u.pixel;
            if (p == end) break;
            if (u.distance > dist[p]) continue;
            for (int j = 0; j < offsets.length; j++) {
                int q = p+offsets[j];
                if (mask[q] == 0) continue;
                double trial = dist[p]+(clearance[p]+clearance[q])*(j < 4 ? .5 : Math.sqrt(.5));
                if (trial < dist[q]) {
                    parent[q] = p;
                    dist[q] = trial;
                    queue.add(new Node(q,trial));
                }
            }
        }
        if (!Double.isFinite(dist[end])) return null;
        int n = 1;
        for (int p = end; p != start; p = parent[p]) n++;
        Point[] path = new Point[n];
        for (int p = end; n > 0; p = parent[p]) path[--n] = new Point(p%w,p/w);
        return path;
    }
}
