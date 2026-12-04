/* Triangle z-buffer for static STL scenes. Pixel coordinates refer to pixel centers.
 * Vertices are metres. Optical z is interpolated using reciprocal depth. */
#include <math.h>
#include <stdint.h>

void raster(const float *tri, const uint8_t *colors, int count,
            const double *view, const double *k, int width, int height,
            uint16_t id, float *depth, uint16_t *mask, uint8_t *rgb) {
    for (int i = 0; i < count; ++i) {
        double x[3], y[3], iz[3];
        int visible = 1;
        for (int j = 0; j < 3; ++j) {
            const float *p = tri + 9*i + 3*j;
            double c[3];
            for (int a = 0; a < 3; ++a) {
                const double *r = view + 4*a;
                c[a] = r[0]*p[0] + r[1]*p[1] + r[2]*p[2] + r[3];
            }
            if (c[2] <= 0.001) { visible = 0; break; }
            iz[j] = 1.0/c[2];
            x[j] = k[0]*c[0]*iz[j] + k[2];
            y[j] = k[1]*c[1]*iz[j] + k[3];
        }
        if (!visible) continue;

        double den = (y[1]-y[2])*(x[0]-x[2]) + (x[2]-x[1])*(y[0]-y[2]);
        if (fabs(den) < 1e-10) continue;
        int x0 = (int)fmax(0, ceil(fmin(x[0], fmin(x[1], x[2]))));
        int y0 = (int)fmax(0, ceil(fmin(y[0], fmin(y[1], y[2]))));
        int x1 = (int)fmin(width-1, floor(fmax(x[0], fmax(x[1], x[2]))));
        int y1 = (int)fmin(height-1, floor(fmax(y[0], fmax(y[1], y[2]))));

        for (int v = y0; v <= y1; ++v) {
            for (int u = x0; u <= x1; ++u) {
                double a = ((y[1]-y[2])*(u-x[2]) + (x[2]-x[1])*(v-y[2]))/den;
                double b = ((y[2]-y[0])*(u-x[2]) + (x[0]-x[2])*(v-y[2]))/den;
                double c = 1 - a - b;
                if (a < -1e-8 || b < -1e-8 || c < -1e-8) continue;
                float z = (float)(1.0/(a*iz[0]+b*iz[1]+c*iz[2]));
                int px = v*width+u;
                if (z >= depth[px]) continue;
                depth[px] = z;
                mask[px] = id;
                for (int ch = 0; ch < 3; ++ch) rgb[3*px+ch] = colors[3*i+ch];
            }
        }
    }
}
