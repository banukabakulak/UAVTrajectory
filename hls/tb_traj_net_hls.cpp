/* tb_traj_net_hls.cpp -- drive the HLS wrapper with the same golden vectors
 * selftest.c uses, and report the error the chosen fixed-point types cost.
 *
 * Under gcc this uses the emulated types in fixed_sim.h, so you get the
 * expected hardware error before installing Vitis. Under Vitis (built with
 * -DUSE_AP_FIXED) it is a C-simulation testbench for the real ap_fixed, and
 * the same file serves as the cosim testbench.
 *
 * The pass thresholds are NOT selftest.c's 1e-3. That figure is for a float
 * implementation, where anything above ~1e-5 means a bug. Here the expected
 * error is one quantisation step of the chosen types, so the thresholds are
 * derived from those types and the terminal residual is required to be
 * EXACTLY zero -- that is the guarantee this wrapper exists to preserve.
 */
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <algorithm>

#include "traj_net.h"          /* dimensions, weights, IN_MU/IN_SD/OUT_SD, U_* */
#include "traj_net_hls.h"

int main(int argc, char **argv)
{
    const char *path = (argc > 1) ? argv[1] : "golden_io.txt";
    FILE *f = fopen(path, "r");
    if (!f) { std::printf("cannot open %s\n", path); return 1; }

    int n;
    if (std::fscanf(f, "%d", &n) != 1) { std::printf("bad header\n"); return 1; }

    /* Optional second argument: stop after this many vectors.
     *
     * This exists for COSIM and nowhere else. RTL co-simulation runs an event
     * simulator over every cycle of every vector -- 256 x 8,952 cycles for the
     * fixed-wing, 256 x 25,312 for the multirotor -- and the quantity it is
     * being run to measure, the latency, is the same on vector 32 as on vector
     * 256. The ACCURACY gates below are what need all 256, and csim already
     * runs them.
     *
     * Leave it unset for csim and for `make`. Setting it changes nothing about
     * the pass criteria, only how many samples they are computed over, so a
     * short cosim run reports a p99 over 32 samples and should not be quoted
     * as the precision result. */
    if (argc > 2) {
        int lim = std::atoi(argv[2]);
        if (lim > 0 && lim < n) {
            n = lim;
            std::printf("(limited to %d vectors -- latency only, not a "
                        "precision result)\n", n);
        }
    }

    double worst_c = 0.0, worst_term = 0.0;
    int    worst_i = -1;
#if HAS_FEAS_HEAD
    double worst_feas = 0.0, closest_feas = 1e30, min_head = 1e30;
    int    feas_flips = 0, head_i = -1;
#endif
    std::vector<double> errs;          /* every coefficient error, for quantiles */
    std::vector<double> per_sample;    /* worst error within each sample */

    for (int s = 0; s < n; s++) {
        float  xf[N_IN], df[3], kaf, ref[12];
#if HAS_FEAS_HEAD
        float  feas_ref = 0.f;
#endif
        feat_t x[N_IN], d[3], ka;
        out_t  c[3][4], feas;

        for (int i = 0; i < N_IN; i++) if (std::fscanf(f, "%f", &xf[i]) != 1) return 1;
        for (int i = 0; i < 3; i++)    if (std::fscanf(f, "%f", &df[i]) != 1) return 1;
        if (std::fscanf(f, "%f", &kaf) != 1) return 1;
        for (int i = 0; i < 12; i++)   if (std::fscanf(f, "%f", &ref[i]) != 1) return 1;
#if HAS_FEAS_HEAD
        if (std::fscanf(f, "%f", &feas_ref) != 1) return 1;
#endif

        for (int i = 0; i < N_IN; i++) x[i] = (double)xf[i];
        for (int i = 0; i < 3; i++)    d[i] = (double)df[i];
        ka = (double)kaf;

        traj_net_hls(x, d, ka, c, &feas);

        double this_sample = 0.0;
        for (int ax = 0; ax < 3; ax++) {
            double sum = 0.0;
            for (int k = 0; k < 4; k++) {
                double e = std::fabs((double)c[ax][k] - (double)ref[ax * 4 + k]);
                if (e > worst_c) { worst_c = e; worst_i = s; }
                if (e > this_sample) this_sample = e;
                errs.push_back(e);
                sum += (double)c[ax][k];
            }
            /* the terminal residual is measured against delta_hat AS THE
             * OUTPUT TYPE SEES IT, because that is the arithmetic the
             * hardware performs and the guarantee that is actually claimed */
            double t = std::fabs(sum - (double)(out_t)(double)d[ax]);
            if (t > worst_term) worst_term = t;
        }
#if HAS_FEAS_HEAD
        double fe = std::fabs((double)feas - (double)feas_ref);
        if (fe > worst_feas) worst_feas = fe;
        /* The logit's VALUE is not the deliverable -- its SIGN is. A logit
         * error only matters where it changes the answer, so count that
         * directly instead of reporting a magnitude nobody can act on. */
        if ((((double)feas > 0.0) != ((double)feas_ref > 0.0))) feas_flips++;
        double m = std::fabs((double)feas_ref);
        if (m < closest_feas) closest_feas = m;
        /* The number that actually says whether the decision is safe is the
         * PER-SAMPLE headroom: how far this logit sat from zero, less the
         * error fixed point introduced on THIS sample. Comparing a worst-case
         * error against a smallest-margin taken from some other sample is not
         * the same claim and is easy to state too strongly. Positive = never
         * flipped; the minimum over samples is the margin that remains. */
        double head = m - fe;
        if (head < min_head) { min_head = head; head_i = s; }
#endif
        per_sample.push_back(this_sample);
    }
    fclose(f);
    std::sort(errs.begin(), errs.end());
    std::sort(per_sample.begin(), per_sample.end());
    auto q = [&](const std::vector<double> &v, double p) {
        return v.empty() ? 0.0 : v[(size_t)(p * (v.size() - 1))];
    };

    /* one step of the output grid, and a generous multiple of it for the
     * coefficients, which accumulate the core's error as well as their own */
    const double out_step = std::ldexp(1.0, -(OUT_W - OUT_I));

    /* Is the core under test the SAME FUNCTION as the golden reference?
     *
     * golden_io.txt was written by the float model, which carries the
     * training-time activation fake-quantiser. The reference core in
     * traj_net_hls.cpp reproduces that exactly, so a coefficient comparison is
     * meaningful and the tolerance below is a real precision gate.
     *
     * Built with -DCORE_FIXED and CORE_AQ=0 -- which is the SHIPPED hardware
     * configuration, and what a stock hls4ml core does -- the core has no
     * fake-quantiser at all. It is then a different function from the golden
     * reference by design, not by imprecision, and the two disagree by about
     * half an activation step (A_RANGE/127) amplified through the layers. On
     * this build the coefficient numbers below are DESCRIPTIVE, not a test:
     * gating on them would be measuring the modelling choice, not the port.
     *
     * The terminal residual is still gated, hard, in every configuration --
     * that is the structural claim and it holds whatever the core computes.
     * The core's real cost is measured downstream, in energy and feasibility
     * over the whole test set, by src/fixedpoint.py and docs/core_sweep.py. */
#if defined(CORE_FIXED) && !CORE_AQ
    const bool core_comparable = false;
#else
    const bool core_comparable = true;
#endif

    std::printf("feat<%d,%d> data<%d,%d> acc<%d,%d> out<%d,%d>  samples=%d\n",
                FEAT_W, FEAT_I, DATA_W, DATA_I, ACC_W, ACC_I, OUT_W, OUT_I, n);
    if (!core_comparable)
        std::printf("  [fixed-point core, no activation fake-quantiser: "
                    "a DIFFERENT function from golden_io.txt.\n"
                    "   coefficient errors below are descriptive; only the "
                    "terminal residual is gated.]\n");
    /* Quantiles, not just the max. The max is dominated by rare activation
     * tie-flips in the core -- a pre-activation sitting on a code boundary of
     * the trained 8-bit quantiser, where an LSB of input decides which side it
     * lands. Those are single-sample jumps, not a precision trend, so the max
     * moves non-monotonically with width while the body of the distribution
     * shrinks cleanly. Gate on p99; report the max as information. */
    std::printf("  |c_hls - c_torch|  p50 = %.3e  p95 = %.3e  p99 = %.3e\n",
                q(errs, 0.50), q(errs, 0.95), q(errs, 0.99));
    std::printf("  max |c_hls - c_torch|   = %.3e   (worst at sample %d)\n",
                worst_c, worst_i);
    std::printf("  max terminal residual   = %.3e   (must be exactly 0)\n",
                worst_term);
#if HAS_FEAS_HEAD
    std::printf("  feasibility decision     : %d / %d flipped   "
                "(max logit err %.2e, closest logit to 0 %.2e)\n",
                feas_flips, n, worst_feas, closest_feas);
    std::printf("  smallest per-sample headroom = %+.2e at sample %d"
                "   (|logit| minus this sample's error)\n", min_head, head_i);
#endif
    std::printf("  output grid step        = %.3e\n", out_step);

    /* Terminal exactness is structural: any non-zero value means the
     * subtraction in step 5 was not done in the output type, and the paper's
     * "exact at any word length" claim no longer holds in hardware. */
    if (worst_term != 0.0) {
        std::printf("FAIL: terminal constraint is not exact\n");
        return 2;
    }
    /* The coefficient tolerance is PHYSICAL, not a multiple of a word length.
     *
     * An earlier version gated on 8 output steps, which is wrong in a way
     * worth recording: widening out_t shrinks the threshold, but past a point
     * the error is set by data_t and does not shrink with it -- so improving
     * the output precision made the test fail. A tolerance can only be
     * expressed in terms of the thing that causes the error, or in terms of
     * what the answer is allowed to be wrong by. This is the latter.
     *
     * Scale: the coefficients are dimensionless, with a per-coefficient
     * standard deviation of OUT_SD. Budget the wrapper 1% of the largest of
     * them. That is a claim a reader can evaluate ("the port moves a
     * coefficient by under 1% of its own spread") rather than one that only
     * means something to whoever picked the word lengths. */
    double c_sd = 0.0;
    for (int k = 0; k < 4; k++)
        if ((double)OUT_SD[k] > c_sd) c_sd = (double)OUT_SD[k];
    const double tol = 0.01 * c_sd;
    const double p99 = q(errs, 0.99);
    int flippy = 0;
    for (size_t i = 0; i < per_sample.size(); i++)
        if (per_sample[i] > tol) flippy++;
    std::printf("  tolerance (1%% of largest OUT_SD = %.3f) = %.3e"
                "   samples above it: %d / %d\n",
                c_sd, tol, flippy, (int)per_sample.size());
    if (core_comparable && p99 > tol) {
        std::printf("FAIL: p99 coefficient error exceeds 1%% of coefficient s.d.\n");
        return 3;
    }
    if (!core_comparable)
        std::printf("PASS (terminal residual exact; coefficient error not "
                    "gated on this build -- see the note above)\n");
    else
        std::printf("PASS\n");
    return 0;
}
