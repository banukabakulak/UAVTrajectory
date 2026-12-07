/* traj_net_hls.cpp -- the structural layers, in fixed point.
 *
 * Port of traj_net.c steps 1, 3, 4 and 5. See traj_net_hls.h for why the
 * terminal projection and the clip are written the way they are.
 *
 * Build for synthesis:  include this plus traj_net.h from an export/ dir.
 * Build for gcc test:   see tb_traj_net_hls.cpp.
 */
#include "traj_net_hls.h"
#include <cmath>

/* ------------------------------------------------------------------ *
 * A NOTE ON THE ARITHMETIC BELOW -- read before "simplifying" it.
 *
 * None of the fixed-point expressions cast their operands to double. That is
 * deliberate and it is a synthesis requirement, not a style preference.
 *
 * Both type systems already do the right thing on their own:
 *   - ap_fixed evaluates a * b and a + b in a WIDER type (bit growth) and
 *     quantises on ASSIGNMENT. Writing `acc = acc + w * x;` is therefore a
 *     wide multiply-accumulate followed by one rounding, which is what the
 *     hardware should be.
 *   - fx_t (fixed_sim.h) has no arithmetic operators, only operator double(),
 *     so the same expression promotes to double, evaluates exactly, and
 *     quantises in operator=. Identical semantics.
 *
 * An explicit (double) cast is invisible under gcc and catastrophic under
 * synthesis: it forces the expression into a genuine double-precision operator
 * on the FPGA. An earlier version of this file cast everything to double for
 * the emulation's benefit and would have inferred FP64 multipliers on a part
 * with 80 DSP slices.
 * ------------------------------------------------------------------ */

/* ------------------------------------------------------------------ *
 * The clip's scale factor -- no square root, no divider, no floating point.
 *
 * This step used to read `rmax / hls::sqrt(n2)` under synthesis and
 * `rmax / std::sqrt((double)n2)` under gcc. Three problems, and the first one
 * stopped the Vitis build outright:
 *
 *   1. hls_math.h declares sqrt for double, float, half and the integer
 *      widths -- NOT for ap_fixed. An ap_fixed argument converts implicitly to
 *      several of those, so the call is ambiguous and Vitis 2024.1 refuses it
 *      ("call to 'sqrt' is ambiguous", nine candidates listed). This compiles
 *      cleanly under gcc, where the fx_t stand-in decays to double and picks
 *      the double overload without complaint -- so it is invisible until you
 *      synthesise.
 *
 *   2. The obvious fix, hls::sqrt((float)n2), compiles but instantiates a
 *      floating-point square-root core in a design whose whole argument is
 *      that it is fixed point. Same mistake as the (double) casts removed from
 *      this file earlier, one size smaller.
 *
 *   3. The division is expensive too, and unnecessary.
 *
 * Both go away by solving for the SCALE directly instead of the norm: find the
 * largest s with s^2 * n2 <= rmax2, bit by bit. Two multiplies and a compare
 * per bit, 21 bits, sequentially dependent -- about 21 cycles and one DSP,
 * against a latency budget of milliseconds. Both type systems evaluate it
 * identically (ap_fixed grows the product and quantises on assignment; fx_t
 * promotes to double and quantises on assignment), so the gcc testbench still
 * predicts what the hardware does.
 * ------------------------------------------------------------------ */
static acc_t clip_scale(acc_t n2, acc_t rmax2)
{
    /* Largest s in [0,1) with s^2 * n2 <= rmax2, found bit by bit.
     *
     * Solving for the scale directly rather than computing sqrt(n2) and then
     * dividing removes BOTH expensive operators: no square root and no
     * divider, just two multiplies and a compare per bit. It is only ever
     * called when n2 > rmax2, so the answer is genuinely below 1 and the
     * search never needs an integer part.
     *
     * It also makes the clip approach the limit from BELOW rather than
     * rounding to whichever side is nearer, so the clipped acceleration comes
     * out at or under rmax to within one acc_t LSB, instead of possibly one
     * LSB over it as a rounded division could.
     *
     * NOTE THE INTERMEDIATE. `t * t * n2` written as one expression is fine
     * arithmetically and expensive in hardware: ap_fixed grows the result of
     * every product, so <32,12> * <32,12> is <64,24> and multiplying that by
     * n2 asks for a 96-bit multiplier. Assigning the square back to acc_t
     * first caps the growth at two 32x32 multiplies. The loop is rolled and
     * sequentially dependent, so that is one of each in hardware. */
    acc_t s = (acc_t)0;
    acc_t bit = (acc_t)0.5;

CLIP_SCALE: for (int i = 0; i < 21; i++) {
        const acc_t t  = s + bit;
        const acc_t t2 = t * t;
        if (t2 * n2 <= rmax2) s = t;
        bit = bit * (acc_t)0.5;      /* exact: a shift, not a divide */
    }
    return s;
}

/* Optional instrumentation. Compiled out entirely unless -DHLS_DIAG, so the
 * synthesised code is unaffected; diag2.cpp reads these to attribute error to
 * a stage instead of guessing. */
#ifdef HLS_DIAG
double dg_max_raw, dg_max_c_pre, dg_max_n2, dg_max_rmax2, dg_max_r, dg_max_h0;
int    dg_clipped;
static inline void dg_hit(double &slot, double v)
{ if (std::fabs(v) > slot) slot = std::fabs(v); }
#define DG(slot, v) dg_hit(slot, (double)(v))
#else
#define DG(slot, v) do {} while (0)
#endif

/* ------------------------------------------------------------------ *
 * Reference MLP core.
 *
 * Present so the whole chain can be simulated and checked against
 * golden_io.txt without Vitis. For synthesis, delete this and link the
 * hls4ml-generated function instead -- it will pipeline far better than a
 * plain loop nest, which is the entire reason hls4ml is in the flow.
 *
 * It reproduces traj_net.c EXACTLY, activation fake-quantiser included, and
 * that is deliberate: holding the core faithful is what lets the testbench
 * attribute its error to the wrapper rather than to the core. Note that the
 * real hls4ml core will NOT match this -- it quantises to its own ap_fixed
 * grid instead of the A_RANGE/INT8 scheme the network was trained with, and
 * that difference is a separate measurement (FIXEDWING_IMPROVEMENT.md, in
 * the write-up package's docs/archive/).
 * Swapping the cores therefore changes the expected error; the terminal
 * guarantee below is unaffected either way, which is the point of it.
 * ------------------------------------------------------------------ */
#ifndef USE_HLS4ML_CORE

/* Training-time activation fake-quantiser, applied to the linear output BEFORE
 * the ReLU, matching QLinear.forward() and traj_net.c's aq().
 *
 * Only compiled when something actually calls it: the reference core always
 * does, the fixed-point core only under CORE_AQ. Otherwise Vitis and gcc both
 * warn about an unused static function on every build. */
#if !defined(CORE_FIXED) || CORE_AQ
static double aq1(double v, int layer)
{
    const int b = A_BITS[layer];
    if (b <= 0) return v;                     /* layer kept at full precision */
    const double qmax = (double)((1 << (b - 1)) - 1);
    const double s = (double)A_RANGE[layer] / qmax;
    double q = std::nearbyint(v / s);
    if (q > qmax) q = qmax;
    if (q < -qmax - 1.0) q = -qmax - 1.0;
    return q * s;
}
#endif

#ifndef CORE_FIXED
void mlp_core(const data_t h0[N_IN], data_t raw[N_OUT])
{
    double h1[H1], h2[H2];

L1: for (int j = 0; j < H1; j++) {
#pragma HLS PIPELINE II=1
        double acc = (double)B0[j];
        for (int i = 0; i < N_IN; i++)
            acc += (double)W0[j][i] * (double)h0[i];
        acc = aq1(acc, 0);
        h1[j] = (acc < 0.0) ? 0.0 : acc;                     /* ReLU */
    }

L2: for (int j = 0; j < H2; j++) {
#pragma HLS PIPELINE II=1
        double acc = (double)B1[j];
        for (int i = 0; i < H1; i++)
            acc += (double)W1[j][i] * h1[i];
        acc = aq1(acc, 1);
        h2[j] = (acc < 0.0) ? 0.0 : acc;
    }

L3: for (int j = 0; j < N_OUT; j++) {
#pragma HLS PIPELINE II=1
        double acc = (double)B2[j];
        for (int i = 0; i < H2; i++)
            acc += (double)W2[j][i] * h2[i];
        raw[j] = (data_t)aq1(acc, 2);
    }
}
#endif  /* !CORE_FIXED */

#ifdef CORE_FIXED
/* ------------------------------------------------------------------ *
 * Fixed-point core.
 *
 * Same graph, hardware arithmetic: weights and biases on the wgt_t grid,
 * products accumulated in cacc_t, activations stored in data_t. This is what
 * puts the WHOLE chain -- not just the structural layers -- on the arithmetic
 * the FPGA will actually run, which is the only way the energy/feasibility row
 * prices the real thing.
 *
 * It is a faithful model of a generic hls4ml core, not of the best possible
 * core. A core that carried the trained INT8 integers and one per-layer float
 * scale would be strictly better at the same bit width, because the trained
 * grid is max|W|/127 and ap_fixed's is a power of two. Measuring that gap is
 * the point of the wgt_t sweep.
 *
 * Re-quantising the weight tables on every call is wasteful and deliberate in
 * the C build: caching them would need static state, and this runs 2,540
 * instances in well under a second either way.
 *
 * WHERE THE PARALLELISM COMES FROM -- read this before changing the pragmas.
 *
 * `#pragma HLS PIPELINE` on the loop over NEURONS forces the tool to unroll
 * everything inside it, which is the loop over INPUTS. That asks for one
 * complete dot product every cycle: 64 multipliers per layer, 64 weight reads
 * per cycle (so the weight ROM is fully partitioned into 64 separate ROMs),
 * and one float-to-fixed converter per weight. Measured on the fixed-wing
 * xc7z010: 276 DSP, 236,839 LUT, 127,026 FF for this core alone -- 377%, 1398%
 * and 379% of the part. It does not fit, and it is not close.
 *
 * That parallelism buys latency the application does not need. §7.6 puts the
 * planning requirement at ~2 Hz; the parallel core delivers 6.6 us, which is
 * 151 kHz. Four orders of magnitude of headroom, paid for in silicon that does
 * not exist on this device.
 *
 * So the default is now to pipeline the INPUT loop instead: one multiplier and
 * one accumulator per layer, one weight read per cycle from a single ROM, one
 * converter per layer instead of one per weight. Cost is H*N cycles per layer
 * -- 5,632 for the fixed-wing, 19,200 for the multirotor, i.e. tens to a couple
 * of hundred microseconds. Still four orders of magnitude faster than needed.
 *
 * Build with -DCORE_UNROLL=1 to get the fully parallel version back. Reporting
 * both is worth a table row in the paper: it is the same arithmetic, the same
 * results, and the whole difference is where one pragma sits.
 * ------------------------------------------------------------------ */
#ifndef CORE_UNROLL
#define CORE_UNROLL 0
#endif

/* PIPELINE on the neuron loop unrolls the input loop; PIPELINE on the input
 * loop rolls it. One pragma, two very different machines. */
#if CORE_UNROLL
  #define MAC_PRAGMA_OUTER _Pragma("HLS PIPELINE II=1")
  #define MAC_PRAGMA_INNER
#else
  #define MAC_PRAGMA_OUTER
  #define MAC_PRAGMA_INNER _Pragma("HLS PIPELINE II=1")
#endif
void mlp_core(const data_t h0[N_IN], data_t raw[N_OUT])
{
    data_t h1[H1], h2[H2];

/* The ReLU and the store are done IN THE FIXED-POINT TYPES. An earlier
     * version pulled the accumulator into a `double` local for the compare --
     * harmless under gcc, but a double variable in the middle of the
     * synthesised path, which is the exact hazard the note at the top of this
     * file is about. CORE_AQ is the one place a double survives, and it is a
     * diagnostic build only: aq1() is the training-time fake-quantiser and is
     * not meant to reach hardware. */
FL1: for (int j = 0; j < H1; j++) {
        MAC_PRAGMA_OUTER
        cacc_t acc = (wgt_t)B0[j];
    FL1I: for (int i = 0; i < N_IN; i++) {
            MAC_PRAGMA_INNER
            acc = acc + (wgt_t)W0[j][i] * h0[i];
        }
#if CORE_AQ
        acc = aq1((double)acc, 0);
#endif
        h1[j] = (acc < (cacc_t)0) ? (data_t)0 : (data_t)acc;
    }

FL2: for (int j = 0; j < H2; j++) {
        MAC_PRAGMA_OUTER
        cacc_t acc = (wgt_t)B1[j];
    FL2I: for (int i = 0; i < H1; i++) {
            MAC_PRAGMA_INNER
            acc = acc + (wgt_t)W1[j][i] * h1[i];
        }
#if CORE_AQ
        acc = aq1((double)acc, 1);
#endif
        h2[j] = (acc < (cacc_t)0) ? (data_t)0 : (data_t)acc;
    }

FL3: for (int j = 0; j < N_OUT; j++) {
        MAC_PRAGMA_OUTER
        cacc_t acc = (wgt_t)B2[j];
    FL3I: for (int i = 0; i < H2; i++) {
            MAC_PRAGMA_INNER
            acc = acc + (wgt_t)W2[j][i] * h2[i];
        }
#if CORE_AQ
        acc = aq1((double)acc, 2);
#endif
        raw[j] = (data_t)acc;
    }
}
#endif  /* CORE_FIXED */
#endif

/* ------------------------------------------------------------------ */

void traj_net_hls(const feat_t feats[N_IN], const feat_t delta_hat[3],
                  feat_t kappa_a, out_t c_out[3][4], out_t *feas)
{
#pragma HLS INLINE off

/* ---------------- interface: -DAXI_IF selects a system block --------------
 *
 * WITHOUT this flag the ports stay ap_memory / ap_ctrl_hs -- raw block-RAM
 * ports and a start/done handshake. That is the right thing to synthesise
 * when the question is "what does the planner itself cost", and it is what
 * the out-of-context utilisation and timing in the paper measure. It is not
 * something a processor can talk to.
 *
 * WITH it, everything moves into AXI4-Lite registers on one bundle, so the
 * whole planner is 15 words in and 13 out through a single slave port:
 *
 *     feats[N_IN]        11 (or 10) words
 *     delta_hat[3]        3
 *     kappa_a             1
 *     c_out[3][4]        12  (out)
 *     feas                1  (out)
 *
 * No DMA, no stream, no master port. At the ~2 Hz this application needs,
 * 28 register accesses over AXI-Lite is free -- a few hundred nanoseconds
 * against a 500 ms budget. Adding an m_axi master here would be engineering
 * for a bandwidth problem that does not exist.
 *
 * The two builds are the same arithmetic and produce the same coefficients;
 * they differ only in how the words arrive. Reporting both is the honest
 * thing to do, because the AXI build's utilisation includes the register
 * file and the control logic, which belong to the SYSTEM and not to the
 * planner. Quote the bare build for "what the planner costs" and the AXI
 * build for "what the deployed block costs". Do not present one as the
 * other. */
#ifdef AXI_IF
#pragma HLS INTERFACE s_axilite port=feats     bundle=CTRL
#pragma HLS INTERFACE s_axilite port=delta_hat bundle=CTRL
#pragma HLS INTERFACE s_axilite port=kappa_a   bundle=CTRL
#pragma HLS INTERFACE s_axilite port=c_out     bundle=CTRL
#pragma HLS INTERFACE s_axilite port=feas      bundle=CTRL
#pragma HLS INTERFACE s_axilite port=return    bundle=CTRL
#endif

    /* 1. input normalisation. Division by a compile-time constant is a
     * multiply by its reciprocal; leaving it as a divide would instantiate
     * N_IN dividers for no reason. */
    /* Two loops, and the split is the whole point.
     *
     * This was one UNROLLed loop, for a good reason: IN_SD is a compile-time
     * constant, so unrolling lets the tool fold 1/IN_SD[i] to a literal
     * instead of inferring a divider per element. Correct, and expensive in a
     * way that only synthesis shows -- unrolling also instantiates N_IN
     * parallel copies of the multiply AND of the rounding-and-saturation logic
     * that converts each 65-bit product down to data_t. On the fixed-wing that
     * was 5,152 LUTs of `Expression` in the report, more than a quarter of the
     * whole design, to do eleven multiplies that have microseconds available.
     *
     * Splitting it keeps the constant folding and drops the parallelism. The
     * reciprocal loop is unrolled, so every index is compile-time and every
     * result is a constant: it folds away completely and costs no hardware.
     * The work loop is then pipelined, i.e. rolled -- one multiplier, one
     * rounding path, N_IN cycles. */
    feat_t inv_sd[N_IN];
INV: for (int i = 0; i < N_IN; i++) {
#pragma HLS UNROLL
        inv_sd[i] = (feat_t)(1.0f / IN_SD[i]);   /* constant-folded, no logic */
    }

    data_t h0[N_IN];
NORM: for (int i = 0; i < N_IN; i++) {
#pragma HLS PIPELINE II=1
        h0[i] = (feats[i] - (feat_t)IN_MU[i]) * inv_sd[i];
        DG(dg_max_h0, h0[i]);
    }

    /* 2. MLP core */
    data_t raw[N_OUT];
    mlp_core(h0, raw);
    for (int j = 0; j < N_OUT; j++) DG(dg_max_raw, raw[j]);

#if HAS_FEAS_HEAD
    if (feas) *feas = raw[12];
#else
    if (feas) *feas = out_t(0.0);
#endif

    /* 3. per-coefficient output scaling, kept wide: these feed the clip and
     * the projection, and quantising them to out_t here would throw away
     * precision that step 5 still needs. */
    acc_t c[3][4];
SCALE: for (int ax = 0; ax < 3; ax++) {
#pragma HLS PIPELINE II=1
        for (int k = 0; k < 4; k++)
            { c[ax][k] = raw[ax * 4 + k] * (data_t)OUT_SD[k];
              DG(dg_max_c_pre, c[ax][k]); }
    }

    /* 4. radial clip on the initial acceleration: ||c2|| <= rmax.
     * Compared as squares -- exact, no sqrt on the branch, and no epsilon
     * needed for the zero case (traj_net.c's "+1e-9" is far below one LSB
     * here and would round away, leaving a division by zero). */
#if CLIP_A0
    {
        acc_t n2 = 0;
        for (int ax = 0; ax < 3; ax++)
            n2 = n2 + c[ax][0] * c[ax][0];

        const acc_t rmax = kappa_a * (feat_t)(0.5f * (1.0f - CLIP_MARGIN));
        const acc_t rmax2 = rmax * rmax;

        DG(dg_max_n2, n2); DG(dg_max_rmax2, rmax2);
        if (n2 > rmax2 && n2 > 0) {
#ifdef HLS_DIAG
            dg_clipped++;
#endif
            const acc_t s = clip_scale(n2, rmax2);
            for (int ax = 0; ax < 3; ax++)
                c[ax][0] = c[ax][0] * s;
        }
    }
#endif

    /* 5. terminal projection.
     *
     * The residual is formed in acc_t and spread over the tail coefficients
     * with U_TAIL (CLIP_A0: c2 is already fixed by the clip and must not
     * move) or over all four with U_FULL. The final coefficient is then
     * obtained by SUBTRACTION in the output type, which is what makes
     * sum_k c[ax][k] == delta_hat[ax] hold exactly in out_t rather than to
     * within sum(U)-1 and the output quantisation. */
PROJ: for (int ax = 0; ax < 3; ax++) {
#pragma HLS PIPELINE II=1
        /* Close the sum against delta_hat AS THE OUTPUT TYPE REPRESENTS IT.
         * Using the input-typed value instead makes the guarantee hold only
         * when data_t and out_t share a grid: with data<20,8> into out<16,8>
         * the last coefficient rounds and the sum misses by one output step.
         * The honest statement of the guarantee is "the outputs sum to the
         * target as the output type can express it", and this is what makes
         * that true for any pair of types. */
        const out_t d_out = delta_hat[ax];

        acc_t r = d_out;
        for (int k = 0; k < 4; k++) r = r - c[ax][k];
        DG(dg_max_r, r);

#if CLIP_A0
        c_out[ax][0] = c[ax][0];
        c_out[ax][1] = c[ax][1] + r * (acc_t)U_TAIL[0];
        c_out[ax][2] = c[ax][2] + r * (acc_t)U_TAIL[1];
#else
        c_out[ax][0] = c[ax][0] + r * (acc_t)U_FULL[0];
        c_out[ax][1] = c[ax][1] + r * (acc_t)U_FULL[1];
        c_out[ax][2] = c[ax][2] + r * (acc_t)U_FULL[2];
#endif
        /* the last coefficient closes the sum exactly, in out_t */
        c_out[ax][3] = d_out - c_out[ax][0] - c_out[ax][1] - c_out[ax][2];
    }
}
