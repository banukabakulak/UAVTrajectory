/* run_batch.cpp -- push a whole test set through the fixed-point wrapper.
 *
 * tb_traj_net_hls.cpp answers "how far from the float model is the hardware".
 * This answers the question a reviewer actually asks: "what does the aircraft
 * do". It emits coefficients for every instance so Python can score them with
 * the same energy/feasibility code every other row in the comparison table
 * uses -- no second scorer, no second definition of 'infeasible'.
 *
 * The point of doing it in C++ rather than re-implementing ap_fixed in NumPy
 * is that this is the SAME source that goes to Vitis. A NumPy twin would be a
 * second implementation, and the row would then measure whichever of the two
 * had the bug.
 *
 *   in   : n, then per instance  N_IN feats / 3 delta_hat + 1 kappa_a
 *          (golden_io.txt's layout minus the reference block, so the same
 *           writer serves both)
 *   out  : "# feat<..> data<..> acc<..> out<..>" then 12 coefficients per
 *          line, plus the feasibility logit when the model has a head
 *
 * Build:  g++ -O2 -I. -I../export_fw -o run_batch run_batch.cpp traj_net_hls.cpp
 */
#include <cstdio>
#include <cstdlib>
#include <string>

#include "traj_net.h"
#include "traj_net_hls.h"

int main(int argc, char **argv)
{
    if (argc < 3) {
        std::printf("usage: run_batch <in.txt> <out.txt> [--raw]\n");
        return 1;
    }
    /* --raw dumps the CORE's outputs instead of the finished coefficients, so
     * this core can be compared against an hls4ml-generated one on equal terms.
     * Comparing finished coefficients would fold in the structural layers, and
     * comparing against golden_io.txt would compare a no-aq core against an
     * aq'd reference -- two different functions, which is not a precision
     * measurement at all. */
    const bool dump_raw = (argc > 3 && std::string(argv[3]) == "--raw");
    FILE *fi = std::fopen(argv[1], "r");
    if (!fi) { std::printf("cannot open %s\n", argv[1]); return 1; }
    FILE *fo = std::fopen(argv[2], "w");
    if (!fo) { std::printf("cannot write %s\n", argv[2]); return 1; }

    int n;
    if (std::fscanf(fi, "%d", &n) != 1) { std::printf("bad header\n"); return 1; }

    std::fprintf(fo, "# feat<%d,%d> data<%d,%d> acc<%d,%d> out<%d,%d> n=%d feas=%d\n",
                 FEAT_W, FEAT_I, DATA_W, DATA_I, ACC_W, ACC_I,
                 OUT_W, OUT_I, n, (int)HAS_FEAS_HEAD);

    for (int s = 0; s < n; s++) {
        float  xf[N_IN], df[3], kaf;
        feat_t x[N_IN], d[3], ka;
        out_t  c[3][4], feas;

        for (int i = 0; i < N_IN; i++)
            if (std::fscanf(fi, "%f", &xf[i]) != 1) {
                std::printf("truncated at instance %d\n", s); return 2;
            }
        for (int i = 0; i < 3; i++)
            if (std::fscanf(fi, "%f", &df[i]) != 1) {
                std::printf("truncated at instance %d\n", s); return 2;
            }
        if (std::fscanf(fi, "%f", &kaf) != 1) {
            std::printf("truncated at instance %d\n", s); return 2;
        }

        for (int i = 0; i < N_IN; i++) x[i] = (double)xf[i];
        for (int i = 0; i < 3; i++)    d[i] = (double)df[i];
        ka = (double)kaf;

        if (dump_raw) {
            /* normalise exactly as the wrapper does, then just the core */
            data_t h0[N_IN], rw[N_OUT];
            for (int i = 0; i < N_IN; i++)
                h0[i] = (double)(((double)x[i] - (double)IN_MU[i])
                                 / (double)IN_SD[i]);
            mlp_core(h0, rw);
            for (int j = 0; j < N_OUT; j++)
                std::fprintf(fo, "%.9g ", (double)rw[j]);
            std::fprintf(fo, "\n");
            continue;
        }

        traj_net_hls(x, d, ka, c, &feas);

        /* %.9g round-trips a float exactly, so the only quantisation in the
         * pipeline is the one being measured */
        for (int ax = 0; ax < 3; ax++)
            for (int k = 0; k < 4; k++)
                std::fprintf(fo, "%.9g ", (double)c[ax][k]);
#if HAS_FEAS_HEAD
        std::fprintf(fo, "%.9g", (double)feas);
#endif
        std::fprintf(fo, "\n");
    }
    std::fclose(fi);
    std::fclose(fo);
    std::printf("wrote %d instances to %s\n", n, argv[2]);
    return 0;
}
