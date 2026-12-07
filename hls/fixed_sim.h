/* fixed_sim.h -- a gcc-buildable stand-in for ap_fixed<W,I,Q,O>.
 *
 * Why this exists: traj_net_hls.cpp is the file you will synthesise, and you
 * should be able to test its arithmetic BEFORE installing Vitis. Under
 * synthesis (or any build with USE_AP_FIXED) the real ap_fixed is used and
 * this header is not compiled at all; otherwise these classes emulate the same
 * quantisation so the same source runs under plain gcc and reports the error
 * you should expect from hardware.
 *
 * It is an emulation, not a bit-exact model. It reproduces the two things that
 * actually change results -- the quantisation grid (step 2^-(W-I)) and the
 * range limit (+/-2^(I-1)) -- and follows ap_fixed's rule that arithmetic is
 * evaluated wide and quantised on ASSIGNMENT, by promoting every operation to
 * double and quantising in the constructor. It does not model ap_fixed's exact
 * intermediate bit-growth, so treat a disagreement with C simulation as a
 * reason to trust Vitis, not this.
 *
 * A note on defaults, because it is a real hazard: ap_fixed<W,I> with no
 * further arguments is AP_TRN (truncate toward -inf) and AP_WRAP (overflow
 * WRAPS, silently, to the opposite end of the range). hls4ml_config.yml asks
 * for a bare ap_fixed<16,8>, so that is what the MLP core currently gets. A
 * wrapper that wraps on overflow does not fail loudly, it produces a plausible
 * wrong trajectory -- so the wrapper types below are explicitly AP_RND, AP_SAT.
 */
#ifndef FIXED_SIM_H
#define FIXED_SIM_H

#ifdef USE_AP_FIXED
  #include <ap_fixed.h>
  #define FX(W, I) ap_fixed<W, I, AP_RND, AP_SAT>
  /* Rounding and saturation are NOT free: each costs a comparison tree and an
   * adder in the datapath, and on a value that is written once per clock in a
   * pipelined loop that lands on the critical path. FX_RAW is for a value that
   * is provably exact and provably in range, where both modes would be dead
   * logic -- see cacc_t in traj_net_hls.h. Do not use it anywhere the value
   * can actually round or overflow: AP_WRAP fails silently. */
  #define FX_RAW(W, I) ap_fixed<W, I>
#else

#include <cmath>

enum fx_round { FX_TRN, FX_RND };
enum fx_over  { FX_WRAP, FX_SAT };

template <int W, int I, fx_round Q = FX_RND, fx_over O = FX_SAT>
class fx_t {
    double v_;

    static double step()  { return std::ldexp(1.0, -(W - I)); }
    static double hi()    { return std::ldexp(1.0, I - 1) - step(); }
    static double lo()    { return -std::ldexp(1.0, I - 1); }

    static double quant(double x)
    {
        const double s = step();
        double r = (Q == FX_RND) ? std::nearbyint(x / s) * s
                                 : std::floor(x / s) * s;
        if (r > hi()) {
            if (O == FX_SAT) return hi();
            /* AP_WRAP: fold back into range, the behaviour that makes a bare
             * ap_fixed dangerous. Modelled so the hazard is reproducible. */
            const double span = std::ldexp(1.0, I);
            r = std::fmod(r - lo(), span); if (r < 0) r += span; r += lo();
        } else if (r < lo()) {
            if (O == FX_SAT) return lo();
            const double span = std::ldexp(1.0, I);
            r = std::fmod(r - lo(), span); if (r < 0) r += span; r += lo();
        }
        return r;
    }

public:
    fx_t() : v_(0.0) {}
    fx_t(double x) : v_(quant(x)) {}
    fx_t &operator=(double x) { v_ = quant(x); return *this; }
    operator double() const { return v_; }

    /* Conversion between two fx_t widths, in ONE user-defined step.
     *
     * Without these, `acc_t r = some_out_t;` needs fx_t -> double -> fx_t,
     * which is two user-defined conversions and therefore illegal implicitly,
     * while the very same line is fine for a real ap_fixed. The emulation has
     * to accept everything ap_fixed accepts or the synthesisable source cannot
     * also be the source that compiles under gcc -- and it was only the
     * (double) casts that were papering over this, the same casts that would
     * have inferred FP64 hardware. */
    template <int W2, int I2, fx_round Q2, fx_over O2>
    fx_t(const fx_t<W2, I2, Q2, O2> &o) : v_(quant((double)o)) {}

    template <int W2, int I2, fx_round Q2, fx_over O2>
    fx_t &operator=(const fx_t<W2, I2, Q2, O2> &o)
    { v_ = quant((double)o); return *this; }
};

#define FX(W, I)     fx_t<W, I, FX_RND, FX_SAT>
#define FX_RAW(W, I) fx_t<W, I, FX_TRN, FX_WRAP>

#endif  /* USE_AP_FIXED */
#endif  /* FIXED_SIM_H */
