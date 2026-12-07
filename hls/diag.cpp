/* diag.cpp -- why does the coefficient error move non-monotonically with
 * data_t width?  Counts, per sample, how many activation fake-quantiser
 * decisions in the reference core land differently when h0 is quantised to
 * data_t than when it is kept in double.
 *
 * If that count is non-zero on the worst sample, the error is a tie-flip in
 * the CORE's aq() -- a step function -- and not a rounding loss in the
 * wrapper. Build:  g++ -O2 -I. -I../export_mr -DDATA_W=24 -DDATA_I=8 diag.cpp
 */
#include <cstdio>
#include <cmath>
#include "traj_net.h"
#include "traj_net_hls.h"

static double aqd(double v, int layer, double *dist)
{
    const int b = A_BITS[layer];
    if (b <= 0) { if (dist) *dist = 1.0; return v; }
    const double qmax = (double)((1 << (b - 1)) - 1);
    const double s = (double)A_RANGE[layer] / qmax;
    double t = v / s;
    double q = std::nearbyint(t);
    if (dist) *dist = std::fabs(t - q);          /* 0 = exactly on a tie edge? */
    if (q > qmax) q = qmax;
    if (q < -qmax - 1.0) q = -qmax - 1.0;
    return q * s;
}

/* run the core in double, from a given h0, recording the integer codes */
static void core_codes(const double h0[N_IN], long code1[H1], long code2[H2],
                       double out[N_OUT], double *min_margin)
{
    double h1[H1], h2[H2];
    double mm = 1e9;
    for (int j = 0; j < H1; j++) {
        double acc = B0[j], d;
        for (int i = 0; i < N_IN; i++) acc += (double)W0[j][i] * h0[i];
        double a = aqd(acc, 0, &d);
        double s = (double)A_RANGE[0] / 127.0;
        code1[j] = lround(a / s);
        /* margin = how far from the midpoint between two codes */
        double m = std::fabs(0.5 - d);
        if (0.5 - d < mm) mm = 0.5 - d;
        (void)m;
        h1[j] = a < 0 ? 0 : a;
    }
    for (int j = 0; j < H2; j++) {
        double acc = B1[j], d;
        for (int i = 0; i < H1; i++) acc += (double)W1[j][i] * h1[i];
        double a = aqd(acc, 1, &d);
        double s = (double)A_RANGE[1] / 127.0;
        code2[j] = lround(a / s);
        if (0.5 - d < mm) mm = 0.5 - d;
        h2[j] = a < 0 ? 0 : a;
    }
    for (int j = 0; j < N_OUT; j++) {
        double acc = B2[j];
        for (int i = 0; i < H2; i++) acc += (double)W2[j][i] * h2[i];
        out[j] = acc;
    }
    if (min_margin) *min_margin = mm;
}

int main(int argc, char **argv)
{
    const char *path = (argc > 1) ? argv[1] : "golden_io.txt";
    FILE *f = fopen(path, "r");
    if (!f) { std::printf("cannot open %s\n", path); return 1; }
    int n; if (std::fscanf(f, "%d", &n) != 1) return 1;

    int    tot_flips = 0, samples_with_flips = 0, worst_flips = 0, worst_i = -1;
    double worst_raw = 0.0, worst_h0 = 0.0, closest_tie = 1e9;

    for (int s = 0; s < n; s++) {
        float xf[N_IN], df[3], kaf, ref[12], fr;
        for (int i = 0; i < N_IN; i++) if (std::fscanf(f, "%f", &xf[i]) != 1) return 1;
        for (int i = 0; i < 3; i++)    if (std::fscanf(f, "%f", &df[i]) != 1) return 1;
        if (std::fscanf(f, "%f", &kaf) != 1) return 1;
        for (int i = 0; i < 12; i++)   if (std::fscanf(f, "%f", &ref[i]) != 1) return 1;
#if HAS_FEAS_HEAD
        if (std::fscanf(f, "%f", &fr) != 1) return 1;
#else
        (void)fr;
#endif
        /* h0 in double, and h0 forced onto the data_t grid */
        double h0d[N_IN], h0q[N_IN];
        for (int i = 0; i < N_IN; i++) {
            h0d[i] = ((double)xf[i] - (double)IN_MU[i]) / (double)IN_SD[i];
            /* Mirror the wrapper exactly: the raw feature arrives on the
             * feat_t grid, is normalised, and lands on the data_t grid. Both
             * steps matter and the first is amplified by 1/IN_SD, which is
             * why feat_t is a separate, wider type. */
            feat_t fq = (double)xf[i];
            data_t t = (((double)fq - (double)IN_MU[i]) / (double)IN_SD[i]);
            h0q[i] = (double)t;
            double e = std::fabs(h0q[i] - h0d[i]);
            if (e > worst_h0) worst_h0 = e;
        }

        long c1a[H1], c1b[H1], c2a[H2], c2b[H2];
        double oa[N_OUT], ob[N_OUT], mm;
        core_codes(h0d, c1a, c2a, oa, &mm);
        core_codes(h0q, c1b, c2b, ob, 0);
        if (mm < closest_tie) closest_tie = mm;

        int flips = 0;
        for (int j = 0; j < H1; j++) if (c1a[j] != c1b[j]) flips++;
        for (int j = 0; j < H2; j++) if (c2a[j] != c2b[j]) flips++;
        double dr = 0.0;
        for (int j = 0; j < N_OUT; j++) dr = std::fmax(dr, std::fabs(oa[j] - ob[j]));

        tot_flips += flips;
        if (flips) samples_with_flips++;
        if (dr > worst_raw) { worst_raw = dr; worst_i = s; worst_flips = flips; }
    }
    fclose(f);

    std::printf("feat<%d,%d> data<%d,%d>  n=%d\n",
                FEAT_W, FEAT_I, DATA_W, DATA_I, n);
    std::printf("  max |h0_q - h0|                = %.3e  (data_t step %.3e)\n",
                worst_h0, std::ldexp(1.0, -(DATA_W - DATA_I)));
    std::printf("  activation code flips: total %d over %d/%d samples\n",
                tot_flips, samples_with_flips, n);
    std::printf("  worst raw-output delta         = %.3e at sample %d (%d flips)\n",
                worst_raw, worst_i, worst_flips);
    std::printf("  closest approach to a quantiser tie = %.3e\n", closest_tie);
    std::printf("  activation step L0 = %.4f  L1 = %.4f   max OUT_SD = %.3f\n",
                A_RANGE[0] / 127.0, A_RANGE[1] / 127.0,
                std::fmax(std::fmax(OUT_SD[0], OUT_SD[1]),
                          std::fmax(OUT_SD[2], OUT_SD[3])));
    return 0;
}
