/* traj_net_hls.h -- HLS port of the structural layers around the MLP.
 *
 * hls4ml converts the MLP core and nothing else; build_hls.py says so in its
 * closing comment. Everything that makes the planner's output a valid
 * trajectory rather than twelve numbers lives here:
 *
 *   1. input normalisation      (x - mu) / sd
 *   2. [ MLP core ]             hls4ml, or the reference below
 *   3. per-coefficient scaling  c[ax][k] = raw[4*ax+k] * OUT_SD[k]
 *   4. initial-acceleration clip   ||c2|| <= kappa_a/2 * (1 - margin)
 *   5. terminal projection      sum_k c[ax][k] == delta_hat[ax]
 *
 * Steps 4 and 5 are the two guarantees the paper claims hold exactly at any
 * word length, so they are where fixed point can quietly do damage. Three
 * choices below exist for that reason and are worth understanding before
 * changing any type:
 *
 *   - the terminal residual is computed and applied in a WIDE type. At
 *     ap_fixed<16,8> the step is 2^-8, and U_TAIL reaches 13.3, so a residual
 *     quantised at the output precision would inject 13.3 * 2^-8 = 0.05 of
 *     error into c3 and c4 -- larger than the correction it is applying.
 *
 *   - the LAST coefficient is obtained by subtraction, not by adding
 *     r*U_TAIL[2]. That makes sum_k c[ax][k] == delta_hat[ax] true by
 *     construction in the output type, at any word length. It is not a
 *     rewrite of the maths: sum(U_TAIL) == 1, so in exact arithmetic the two
 *     are identical. But sum(U_TAIL) is 0.99999971 in float, which is why the
 *     C golden model carries a ~1e-6 terminal residual instead of zero. This
 *     version has none.
 *
 *   - the clip compares SQUARED norms, so the branch needs no sqrt and the
 *     n == 0 case needs no epsilon. traj_net.c guards with "+ 1e-9", which is
 *     three orders of magnitude below one LSB at ap_fixed<16,8>: it rounds to
 *     zero and guards nothing. A zero-length acceleration vector would have
 *     divided by zero. The scale factor itself is then found by bisection on
 *     s rather than as rmax/sqrt(n2), so the whole step contains no square
 *     root and no divider -- see clip_scale() in the .cpp for why that is a
 *     synthesis requirement and not just an optimisation.
 */
#ifndef TRAJ_NET_HLS_H
#define TRAJ_NET_HLS_H

/* Dimensions, weights and the IN_MU/IN_SD/OUT_SD/U_TAIL/U_FULL constants all
 * come from the generated header, so this wrapper never duplicates a number
 * that export_hls.py owns and cannot go stale against a retrained network.
 * Point the include path at the export directory you are building:
 *     g++ -I. -I../export_fw ...
 * (Its weight tables are `static const`, so each translation unit gets its own
 * copy -- harmless for a two-file build, and irrelevant under synthesis where
 * the hls4ml core replaces them entirely.) */
#include "traj_net.h"
#include "fixed_sim.h"

/* Precision of the RAW FEATURE interface, before normalisation.
 *
 * This is deliberately NOT data_t, and the reason is the single most important
 * measurement in this file. Normalisation divides by IN_SD, whose smallest
 * entry is 0.105 (fixed-wing) / 0.177 (multirotor), so one LSB of feature error
 * becomes up to 9.5x that in h0. The trained network's activation
 * fake-quantiser has a step of A_RANGE/127 = 0.022, and it is a STEP function:
 * once a perturbed pre-activation crosses a code boundary the activation jumps
 * a whole step and the output moves ~1000x the input perturbation.
 *
 * With a bare ap_fixed<16,8> feature interface that happens on 248/256 and
 * 253/256 golden vectors respectively. It is not rounding noise and it does not
 * shrink smoothly with width -- see the precision sweep (make sweep).
 *
 * 11 (or 10) input words carry no multipliers, so width here is nearly free;
 * spend it. */
#ifndef FEAT_W
#define FEAT_W 32
#define FEAT_I 12
#endif  /* measured knee is <28,12>; <32,12> is free and leaves margin */
typedef FX(FEAT_W, FEAT_I) feat_t;

/* Precision of the MLP core's PORTS: h0 in, raw out.
 *
 * hls4ml_config.yml currently asks for a blanket ap_fixed<16,8>. That is too
 * coarse HERE -- not because of range, but because h0 feeds 64 (or 128)
 * dot products, so a quantisation step of 2^-8 lands a pre-activation on the
 * wrong side of the trained quantiser's code boundary often enough to matter.
 * Measured p99 coefficient error against the float golden model:
 *
 *     data_t     fixed-wing   multirotor
 *     <16,8>      1.10e-01     3.09e-01
 *     <20,8>      1.13e-02     1.34e-02
 *     <24,8>      1.55e-03     1.81e-03      <- flat beyond here
 *
 * This type does NOT set the core's internal multiplier width; that is
 * HLSConfig.Model.Precision and is a separate measurement (see the open item
 * in the precision sweep). Set the core's io precision to match this. */
#ifndef DATA_W
#define DATA_W 24
#define DATA_I 8
#endif
typedef FX(DATA_W, DATA_I)  data_t;

/* Internal precision for the projection and the clip. Wide on purpose -- the
 * wrapper is ~30 MACs, so the extra bits cost almost nothing next to the
 * MLP's 5,632, and they are what keeps the two guarantees intact. */
#ifndef ACC_W
#define ACC_W 32
#define ACC_I 12
#endif
typedef FX(ACC_W, ACC_I) acc_t;

/* Output precision. The terminal constraint stays exact in whatever type this
 * is, because the last coefficient is computed by subtraction in it -- but the
 * coefficients' ACCURACY floor is set here and it is not obvious why: the
 * residual r is closed against delta_hat as out_t represents it, and r is then
 * multiplied by U_TAIL, which reaches 13.3. So half an output step of error in
 * delta_hat becomes 13.3x that in c3 and c4. At <16,8> the floor is
 * 0.0039/2 * 13.3 = 2.6e-2 no matter how wide everything else is; at <20,8> it
 * is 1.6e-3, at <24,8> 2.8e-4.
 *
 * It also sets how exactly the terminal target itself can be stated. The sum
 * closes on delta_hat AS THIS TYPE REPRESENTS IT, so the residual seen from
 * outside is half an LSB of this type -- measured over the whole fixed-wing
 * test set: 1.2e-04 at <20,8>, 8.1e-06 at <24,8>, 4.8e-07 at <28,8>, tracking
 * the step exactly. Energy gap, infeasible and stall rates do not move at all
 * across that range; this is the only column it touches.
 *
 * Twelve output words and no multipliers behind them, so the width is close to
 * free. <24,8> is the default for that reason. */
#ifndef OUT_W
#define OUT_W 24
#define OUT_I 8
#endif
typedef FX(OUT_W, OUT_I)  out_t;

/* ---------------- MLP core precision (-DCORE_FIXED only) ----------------
 *
 * The reference core computes in double so the WRAPPER's error can be
 * attributed to the wrapper. Building with -DCORE_FIXED replaces it with a
 * fixed-point core and puts the whole chain on the hardware's arithmetic.
 *
 * The defaults are a blanket <24,8> for weights AND accumulator because that
 * is what hls4ml applies when hls4ml_config.yml names one Model.Precision --
 * matching it is the point, so the table prices the core that will be built.
 * Measured downstream (docs/core_sweep.py), multirotor energy gap:
 *
 *     blanket <16,8>  +3.83 %      <- what the config used to ask for
 *     blanket <24,8>  +1.81 %
 *     float core      +1.88 %
 *
 * <16,8> costs nearly two points of energy, more than INT8 costs over FP32.
 * It is not the weights that break: 8 integer bits cannot hold a 64-term dot
 * product, so the ACCUMULATOR is what needs the width.
 *
 * A per-layer config does better still at fewer bits -- wgt<12,3> with
 * cacc<24,12> gives +1.79 % -- because max|W| is 2.78 and 2.64, so five of
 * <24,8>'s integer bits are spent on range that does not exist. Set
 * WGT_W/WGT_I separately from CACC_W/CACC_I to model that.
 *
 * A note that matters for how these numbers should be read: the network was
 * trained with a symmetric INT8 quantiser whose scale is max|W|/127 -- a
 * FLOAT scale. ap_fixed pins the binary point, so its grid is a power of two
 * and the trained values do not land on it. wgt_t<8,4> is therefore NOT the
 * INT8 the network was trained at; it is 8 bits spent on a different grid, and
 * it is coarser where it counts because max|W| is not a power of two. That is
 * a real cost of using a generic ap_fixed core rather than carrying the INT8
 * integers and one per-layer scale. */
#ifndef WGT_W
#define WGT_W 24
#define WGT_I 8
#endif
typedef FX(WGT_W, WGT_I) wgt_t;

/* Layer accumulator -- EXACT, and that is a synthesis decision, not a
 * precision one.
 *
 * This was ap_fixed<24,8,AP_RND,AP_SAT>, matching hls4ml's blanket precision.
 * Synthesis showed what that costs. Rounding and saturating on EVERY
 * multiply-accumulate puts a rounding adder and a saturation comparison tree
 * in the inner loop, and the critical path came out at:
 *
 *     48-bit add    3.103 ns      the accumulate
 *     24-bit add    2.314 ns      the rounding
 *     xor/and/or/select chain     the saturation test
 *     store         1.588 ns
 *     ------------------------
 *     10.648 ns estimated against a 10 ns target -> Fmax 93.9 MHz, missed.
 *
 * Widening the accumulator instead makes both modes unreachable, so the tool
 * builds neither. wgt_t<24,8> * data_t<24,8> is exact in 32 fractional bits;
 * 17 integer bits covers +/-65,536, and the largest value reachable here is
 * 2.8 (max |W|) * 128 (data_t saturates there) * 128 terms = 45,875. So the
 * sum is exact and in range BY CONSTRUCTION -- no rounding to do, nothing to
 * saturate, and the accumulate is one wide add.
 *
 * That is also why FX_RAW (AP_TRN, AP_WRAP) is safe here and nowhere else: a
 * wrapping accumulator that could actually wrap would fail silently, which is
 * the hazard fixed_sim.h's header warns about. It cannot wrap here.
 *
 * 49 bits also stays inside a double's 53-bit mantissa, so the gcc stand-in
 * models it exactly and the C testbench still predicts the hardware. */
#ifndef CACC_W
#define CACC_W 49
#define CACC_I 17
#endif
typedef FX_RAW(CACC_W, CACC_I) cacc_t;

/* Apply the training-time activation fake-quantiser inside the core?
 *
 * 1 = faithful to the trained function; the pre-activation is rounded onto the
 *     A_RANGE/127 grid before the ReLU, exactly as QLinear did during training.
 * 0 = what a stock hls4ml core actually does: plain ap_fixed rounding and no
 *     fake-quantiser at all.
 * The two are different functions, and which one is better is a measurement,
 * not a preference -- `make core` reports both. */
#ifndef CORE_AQ
#define CORE_AQ 0
#endif

/* The MLP core: 11 -> 64 -> 64 -> 13 (fixed-wing) or 10 -> 128 -> 128 -> 12
 * (multirotor), ReLU on the hidden layers, linear output. Replace the
 * reference implementation in traj_net_hls.cpp with the hls4ml-generated
 * entry point (ProjectName in hls4ml_config.yml) once it is built. */
void mlp_core(const data_t h0[N_IN], data_t raw[N_OUT]);

/* Full chain. c_out[ax][k] are the dimensionless quintic coefficients,
 * k = 2..5; feas is the feasibility logit, positive meaning predicted
 * feasible. Pass a null feas pointer on a model without a feasibility head. */
void traj_net_hls(const feat_t feats[N_IN], const feat_t delta_hat[3],
                  feat_t kappa_a, out_t c_out[3][4], out_t *feas);

#endif
