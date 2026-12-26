// Finite arguments in the normal range. sin, cos and tan take |x| < 2^(p - 2) pi/2 for the p bits
// of T (about 6.5e6 for float, 3.5e15 for double). tan of three and four float terms holds all its
// terms while |tan x| is below about 2^(122 - 24 N); beyond that it has about 122 - log2 |tan x|
// bits. pow takes x > 0. At most five float terms (a sixth falls below the normal range near 1) and
// eight double terms (the tables of details/multi_float_consts.inc).
//
// precise_exp, precise_log and so on are the same functions with errors below one unit of 2^-(N p),
// for results from 2^(emin + N p + 2) on (emin = -126 for float, -1022 for double). One term is T's
// own function; five float terms are left out (results below about 2^-6 do not have their fifth
// term in the normal range).
#ifndef AOARASHI_MULTI_FLOAT_MATH_H
#define AOARASHI_MULTI_FLOAT_MATH_H

#include "multi_float.h"

#include <numbers>

#define AOARASHI_INCLUDING_MULTI_FLOAT_CONSTS
#include "details/multi_float_consts.inc"
#undef AOARASHI_INCLUDING_MULTI_FLOAT_CONSTS

#ifdef __clang__
// As in multi_float.h.
#if ! defined(__CUDA_ARCH__) && ! defined(__HIP_DEVICE_COMPILE__) && ! defined(__SYCL_DEVICE_ONLY__)
#pragma float_control(precise, on, push)
#pragma clang fp contract(off)
#define AOARASHI_PREAMBLE
#elif defined(__CUDA_ARCH__)
#define AOARASHI_PREAMBLE
#else
#define AOARASHI_PREAMBLE _Pragma("clang fp contract(off)")
#endif
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#define AOARASHI_UNROLL _Pragma("unroll")
#elif defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#if defined(_M_FP_FAST)
#define AOARASHI_PREAMBLE ::aoarashi::details::constant_evaluation_is_inexact_under_fp_fast();
#else
#define AOARASHI_PREAMBLE
#endif
#define AOARASHI_UNROLL
#elif defined(__NVCC__)
#define AOARASHI_PREAMBLE
#define AOARASHI_UNROLL _Pragma("unroll")
#else
#pragma GCC push_options
#pragma GCC optimize("no-fast-math", "fp-contract=off")
#define AOARASHI_PREAMBLE
#define AOARASHI_UNROLL _Pragma("GCC unroll 64")
#endif

// NOLINTBEGIN(*-avoid-c-arrays): amp code cannot call the functions of std::array.
namespace aoarashi::inline v0 {
namespace details {

template<typename Real>
AOARASHI_HOST_DEVICE constexpr int precision() AOARASHI_AMP {
  return std::is_same_v<Real, float> ? 24 : 53;
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr void check_terms() AOARASHI_AMP {
  static_assert(Terms >= 1 && Terms <= (std::is_same_v<Real, float> ? kf_terms : kd_terms), "aoarashi/multi_float_math.h: at most 5 float or 8 double terms");
}

template<int Terms, typename Real, int FloatLength, int DoubleLength>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> from_tables(const float (&f)[FloatLength], const double (&d)[DoubleLength]) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  static_assert(Terms <= (std::is_same_v<Real, float> ? FloatLength : DoubleLength), "a constant of multi_float_consts.inc has too few terms");
  multi_float<Terms, Real> r;
  AOARASHI_UNROLL
  for(int k = 0; k < Terms; ++k) {
    if constexpr(std::is_same_v<Real, float>)
      r.v[k] = k < FloatLength ? f[k] : 0.0f;
    else
      r.v[k] = k < DoubleLength ? d[k] : 0.0;
  }
  return r;
}
// The products of the functions: precise_multiply's without its passes (mul_any); the networks of
// operator* lose bits that the series need. Fast2: two terms by the double-word algorithm, for the
// steps of log of fewer terms than its result, whose errors the next step squares away.
template<bool Fast2 = false, int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> times(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  if constexpr(Fast2 && Terms == 2)
    return mul2(x.v, y.v);
  else
    return mul_any<Terms>(x.v, y.v);
}
// A result that is a product of times made strongly nonoverlapping, as the operations give theirs.
// product_passes does not hold where the factors are products themselves; N passes do while the
// product overlaps by up to an ulp (checked with FPANVerifier), which in the functions it has
// not exceeded 3/4 of. Two terms are so already.
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> result(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return passes<(Terms <= 2 ? 0 : Terms)>(x);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> inv_fact(int k, bool negative) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  multi_float<Terms, Real> r = from_tables<Terms, Real>(kf_inv_fact[k], kd_inv_fact[k]);
  return negative ? -r : r;
}

AOARASHI_HOST_DEVICE constexpr float pow2(float, int k) AOARASHI_AMP {
  AOARASHI_PREAMBLE return __builtin_bit_cast(float, static_cast<unsigned>(k + 127) << 23u);
}
AOARASHI_HOST_DEVICE constexpr double pow2(double, int k) AOARASHI_AMP {
  AOARASHI_PREAMBLE return pow2d(k);
}
// For |x| below 2^(p - 2).
AOARASHI_HOST_DEVICE constexpr float rint(float x) AOARASHI_AMP {
  AOARASHI_PREAMBLE return (x + 0x1.8p23f) - 0x1.8p23f;
}
AOARASHI_HOST_DEVICE constexpr double rint(double x) AOARASHI_AMP {
  AOARASHI_PREAMBLE return (x + 0x1.8p52) - 0x1.8p52;
}
// x converted to int, NaN to 0 and the rest saturated, as amp code converts (llvm.fptosi.sat,
// Direct3D's ftoi): static_cast of NaN on the cpu side is undefined.
template<typename Real>
AOARASHI_HOST_DEVICE constexpr int saturated_int(Real x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  if(x != x)
    return 0;
  if(x <= Real(-2147483648.0))
    return -2147483647 - 1;
  if(x >= Real(2147483648.0))
    return 2147483647;
  return static_cast<int>(x);
}
#ifdef __NANOHA_CXX_AMP__
constexpr int to_int(float x) restrict(amp) {
  if(__builtin_is_constant_evaluated())
    return saturated_int(x);
  return static_cast<int>(x);
}
constexpr int to_int(double x) restrict(amp) {
  if(__builtin_is_constant_evaluated())
    return saturated_int(x);
  return static_cast<int>(x);
}
#endif
template<typename Real>
AOARASHI_HOST_DEVICE constexpr int to_int(Real x) AOARASHI_CPU {
  AOARASHI_PREAMBLE return saturated_int(x);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> choose(bool c, const multi_float<Terms, Real>& y, const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  multi_float<Terms, Real> r;
  AOARASHI_UNROLL
  for(int k = 0; k < Terms; ++k)
    r.v[k] = c ? y.v[k] : x.v[k];
  return r;
}

// Five terms and more take the relative bound (rel), four double terms that of expm1 (the steps of
// log of fewer terms than its result aside, whose errors the next step squares away): the absolute
// one allows about the m + 2 bits of 1 / (a 2^-m) more relatively, which shows in the errors of
// four double terms in expm1, not seen for fewer bits. Degree 1000: 1 / k! beyond the table.
inline constexpr int inv_fact_last = static_cast<int>(sizeof(kd_inv_fact) / sizeof(kd_inv_fact[0])) - 1;
AOARASHI_HOST_DEVICE constexpr double series_term(double a, int m, int e, int s, int j) AOARASHI_AMP {
  const int n = e + (s * j);
  double t = 1;
  for(int i = 1; i <= n; ++i)
    t = t * a / (static_cast<double>(1u << static_cast<unsigned>(m < 30 ? m : 30)) * i);
  return t;
}
AOARASHI_HOST_DEVICE constexpr int series_degree(double a, int m, int e, int s, int bits, bool rel) AOARASHI_AMP {
  double eps = rel ? series_term(a, m, e, s, 0) : 1;
  for(int i = 0; i < bits; ++i)
    eps /= 2;
  for(int d = 0; e + (s * d) <= inv_fact_last; ++d)
    if(series_term(a, m, e, s, d + 1) < eps)
      return d;
  return 1000;
}
AOARASHI_HOST_DEVICE constexpr int series_halvings(double a, int e, int s, int bits, bool rel) AOARASHI_AMP {
  int best = 0;
  int cost = 1000;
  for(int m = 0; m <= 20; ++m) {
    const int d = series_degree(a, m, e, s, bits, rel);
    if(d + m < cost)
      cost = d + m, best = m;
  }
  return best;
}

// For |r| <= about ln2/2. Where |r| < 0.35 2^-m, on r without the doublings, so that no term of a
// small r flushes and is then doubled up.
template<bool Fast2 = false, int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> expm1_reduced(const multi_float<Terms, Real>& r) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  constexpr int bits = Terms * precision<Real>() + 6;
  constexpr bool relative = Terms > 4 || (Terms == 4 && std::is_same_v<Real, double> && ! Fast2);
  constexpr int halvings = series_halvings(0.35, 1, 1, bits, relative);
  constexpr int degree = series_degree(0.35, halvings, 1, 1, bits, relative) + 1;
  static_assert(degree <= inv_fact_last, "the table of 1 / k! is too short for this N");
  const bool unscaled = abs(r.v[0]) < mul_rn(Real(0.35), pow2(Real(), -halvings));
  const multi_float<Terms, Real> a = mul_pow2(r, unscaled ? Real(1) : pow2(Real(), -halvings));
  multi_float<Terms, Real> p = inv_fact<Terms, Real>(degree, false);
  AOARASHI_UNROLL
  for(int j = degree - 1; j >= 1; --j)
    p = times<Fast2>(p, a) + inv_fact<Terms, Real>(j, false);
  multi_float<Terms, Real> e = times<Fast2>(p, a);
  AOARASHI_UNROLL
  for(int i = 0; i < halvings; ++i)
    e = choose(unscaled, e, times<Fast2>(e, e + Real(2)));
  return e;
}
// x clamped to where exp neither overflows nor flushes beyond doubt (NaN passes): past ln(2 max),
// where e^x / 2 (cosh, sinh) overflows; for double up to 750, as log's Newton steps take e^745
// for the smallest subnormal.
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> exp_clamp(const multi_float<Terms, Real>& x, Real scale) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const Real hi = mul_rn(std::is_same_v<Real, float> ? Real(90) : Real(750), scale);
  const Real lo = mul_rn(std::is_same_v<Real, float> ? Real(-110) : Real(-750), scale);
  return choose(x.v[0] > hi, multi_float<Terms, Real>(hi), choose(x.v[0] < lo, multi_float<Terms, Real>(lo), x));
}
template<int Terms, bool Fast2 = false, int InputTerms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> exp_split(const multi_float<InputTerms, Real>& x, int* k) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const multi_float<InputTerms, Real> xc = exp_clamp(x, Real(1));
  const Real kf = rint(mul_rn(xc.v[0], Real(std::numbers::log2e)));
  const Real m[1] = {-kf};
  const multi_float<InputTerms + 1, Real> ln2 = from_tables<InputTerms + 1, Real>(kf_ln2, kd_ln2);
  *k = to_int(kf);
  return expm1_reduced<Fast2>(take<Terms>(add_any<InputTerms>(xc.v, mul_any<InputTerms + 1>(ln2.v, m).v)));
}
// x 2^k for |k| <= 252 (float) or 2044 (double). k >> 1u is added to the exponent fields (add_exp)
// and the rest is one product, so that only it rounds (or underflows, or overflows); and add_exp
// where its result is below the normal range (k < 0).
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> scale(const multi_float<Terms, Real>& x, int k) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  // NOLINTNEXTLINE(bugprone-signed-bitwise): rounds down.
  const int h = k >> 1u;
  const Real p = pow2(Real(), k - h);
  multi_float<Terms, Real> r;
  AOARASHI_UNROLL
  for(int i = 0; i < Terms; ++i)
    r.v[i] = mul_rn(add_exp(x.v[i], h), p);
  return r;
}

inline constexpr int log0_bits = 21;
// For normal x > 0.
AOARASHI_HOST_DEVICE constexpr float log0(float x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const unsigned u = __builtin_bit_cast(unsigned, x) - 0x3f3504f3u; // the bits of sqrt(1/2)
  // NOLINTNEXTLINE(bugprone-signed-bitwise): rounds down.
  const int e = static_cast<int>(u) >> 23u;
  const float m = __builtin_bit_cast(float, __builtin_bit_cast(unsigned, x) - (static_cast<unsigned>(e) << 23u));
  const float s = (m - 1.0f) / (m + 1.0f);
  const float z = mul_rn(s, s);
  constexpr float ln2 = std::numbers::ln2_v<float>;  // nvcc does not bind a reference to the one of std
  const auto le = mul_rn(static_cast<float>(e), ln2);
  const float s2 = mul_rn(2.0f, s);
  return le + mul_rn(s2, 1.0f + mul_rn(z, (1.0f / 3) + mul_rn(z, (1.0f / 5) + mul_rn(z, 1.0f / 7))));
}
AOARASHI_HOST_DEVICE constexpr double log0(double x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const int e = static_cast<int>((double_hi(x) >> 20u & 0x7ffu)) - 1023;
  // in [1, 2] (subnormal x: x 2^1023 below 1, which log0(float) takes as it is)
  const double d = (double_hi(x) & 0x7ff00000u) == 0u ? mul_rn(x, 0x1p1023) : make_double(double_lo(x), (double_hi(x) & 0x000fffffu) | 0x3ff00000u);
  const auto m = static_cast<float>(d);
  constexpr double ln2 = std::numbers::ln2;
  return mul_rn(static_cast<double>(e), ln2) + static_cast<double>(log0(m));
}
template<typename Real>
AOARASHI_HOST_DEVICE constexpr int log_steps(int terms) AOARASHI_AMP {
  int s = 0;
  for(int b = log0_bits; b < terms * precision<Real>() + 6; b *= 2)
    ++s;
  return s;
}
template<typename Real>
AOARASHI_HOST_DEVICE constexpr int log_terms(int terms, int step) AOARASHI_AMP {
  int b = log0_bits;
  for(int i = 0; i <= step; ++i)
    b *= 2;
  const int k = (b + 6 + precision<Real>() - 1) / precision<Real>();
  if(k < 2)
    return terms < 2 ? terms : 2;
  return k > terms ? terms : k;
}
// x e^-y - 1 as (u - 1) + u e with u = x 2^k, which is near 1, so that neither part cancels. log1p
// takes x + e + x e where k = 0: 1 + x would drop the low terms of a small x.
template<int Terms, int Step, bool Log1p, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> log_newton(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  if constexpr(Step == log_steps<Real>(Terms)) {
    return y;
  }
  else {
    constexpr int step_terms = log_terms<Real>(Terms, Step);
    constexpr bool fast2 = step_terms < Terms;
    const multi_float<step_terms, Real> xk = take<step_terms>(x);
    const multi_float<step_terms, Real> yk = take<step_terms>(y);
    int k = 0;
    // 1 + x from all the terms of x: near -1 the ones beyond K show in it.
    const multi_float<step_terms, Real> e = exp_split<step_terms, fast2>(-yk, &k);
    const multi_float<step_terms, Real> u = scale(Log1p ? take<step_terms>(x + Real(1)) : xk, k);
    multi_float<step_terms, Real> t = (u - Real(1)) + times<fast2>(u, e);
    if constexpr(Log1p)
      t = choose(k == 0, (xk + e) + times<fast2>(xk, e), t);
    return log_newton<Terms, Step + 1, Log1p>(x, take<Terms>(yk + t));
  }
}

// *s = sin r and *c = cos r - 1 for |r| <= about pi/4. Where |r| < 0.786 2^-m, on r without the
// doublings, as expm1_reduced.
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr void sin_cos_reduced(const multi_float<Terms, Real>& r, multi_float<Terms, Real>* s, multi_float<Terms, Real>* c) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  constexpr int bits = Terms * precision<Real>() + 6;
  constexpr int halvings = series_halvings(0.786, 1, 2, bits, Terms > 4);
  constexpr int degree_sin = series_degree(0.786, halvings, 1, 2, bits, Terms > 4);
  constexpr int degree_cos = series_degree(0.786, halvings, 2, 2, bits, Terms > 4);
  static_assert(degree_sin < 1000 && degree_cos < 1000, "the table of 1 / k! is too short for this N");
  const bool unscaled = abs(r.v[0]) < mul_rn(Real(0.786), pow2(Real(), -halvings));
  const multi_float<Terms, Real> a = mul_pow2(r, unscaled ? Real(1) : pow2(Real(), -halvings));
  const multi_float<Terms, Real> z = times(a, a);
  multi_float<Terms, Real> ps = inv_fact<Terms, Real>((2 * degree_sin) + 1, degree_sin % 2 != 0);
  AOARASHI_UNROLL
  for(int j = degree_sin - 1; j >= 0; --j)
    ps = times(ps, z) + inv_fact<Terms, Real>((2 * j) + 1, j % 2 != 0);
  multi_float<Terms, Real> pc = inv_fact<Terms, Real>((2 * degree_cos) + 2, degree_cos % 2 == 0);
  AOARASHI_UNROLL
  for(int j = degree_cos - 1; j >= 0; --j)
    pc = times(pc, z) + inv_fact<Terms, Real>((2 * j) + 2, j % 2 == 0);
  multi_float<Terms, Real> sn = times(a, ps);
  multi_float<Terms, Real> cm = times(z, pc);
  AOARASHI_UNROLL
  for(int i = 0; i < halvings; ++i) {
    const multi_float<Terms, Real> s2 = mul_pow2(times(sn, cm + Real(1)), Real(2));
    cm = choose(unscaled, cm, mul_pow2(times(cm, cm + Real(2)), Real(2)));
    sn = choose(unscaled, sn, s2);
  }
  *s = result(sn);
  *c = cm;
}
// x = k pi/2 + r: returns r, and k mod 4 in *q. k rounds x 2/pi from the exact product x0 c0 (c =
// 2/pi in two terms) and the rest of x0 c and x1 c0, so that |r| <= pi/4 to the top of the domain.
// k pi/2 in 2N + 1 terms keeps N terms of r down to |r| ~ |x| 2^-(N + 1) p, where x is near k pi/2.
// Float: at most seven terms (k pi/2 2^-151 is below the normal range), of k 2^-64 (by the
// exponent: not a product of powers of two, which a driver may multiply first) and pi/2 2^64,
// whose terms below 2^-126 those of k pi/2 need.
template<int ResultTerms, int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<ResultTerms, Real> rem_pio2(const multi_float<Terms, Real>& x, int* q) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const multi_float<2, Real> c = from_tables<2, Real>(kf_2_pi, kd_2_pi);
  Real e;
  const Real p = two_prod(x.v[0], c.v[0], &e);
  const Real k0 = rint(p);
  const Real k = k0 + rint((p - k0) + (e + (mul_rn(x.v[0], c.v[1]) + (Terms > 1 ? mul_rn(x.v[Terms > 1 ? 1 : 0], c.v[0]) : Real(0)))));
  *q = to_int(k - mul_rn(Real(4), rint(mul_rn(k - Real(1.5), Real(0.25))))); // 0 .. 3
  constexpr bool is_float = std::is_same_v<Real, float>;
  constexpr int pio2_terms = is_float && (2 * Terms) + 1 > 7 ? 7 : (2 * Terms) + 1;
  const multi_float<pio2_terms + 1, Real> pio2 = from_tables<pio2_terms + 1, Real>(kf_pi_2_2p64, low_level::pi_2_double);
  const Real m[1] = {is_float ? add_exp(-k, -64) : -k};
  return add_any<ResultTerms>(x.v, mul_any<pio2_terms>(pio2.v, m).v);
}

template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> exp(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  int k = 0;
  const multi_float<Terms, Real> e = exp_split<Terms>(x, &k);
  return scale(e + Real(1), k);
}
// Where e^x is beyond 2^(N p + 2), -1 does not show, and 2^k alone may overflow.
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> expm1(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  int k = 0;
  const multi_float<Terms, Real> e = exp_split<Terms>(x, &k);
  const bool big = x.v[0] > Real((Terms * precision<Real>() + 2) * 0.7);
  return choose(big, scale(e + Real(1), k), scale(e, k) + (scale(multi_float<Terms, Real>(Real(1)), k) - Real(1)));
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> exp2(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const multi_float<Terms, Real> xc = exp_clamp(x, Real(std::numbers::log2e));
  const Real kf = rint(xc.v[0]);
  const multi_float<Terms + 1, Real> ln2 = from_tables<Terms + 1, Real>(kf_ln2, kd_ln2);
  const multi_float<Terms, Real> e = expm1_reduced(mul_any<Terms>((xc - kf).v, ln2.v));
  return scale(e + Real(1), to_int(kf));
}
// 10^x = e^(x ln10): x ln10 in N + 1 terms, so that its error does not grow with x.
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> exp10(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const multi_float<Terms, Real> xc = exp_clamp(x, Real(std::numbers::log10e));
  const multi_float<Terms + 1, Real> ln10 = from_tables<Terms + 1, Real>(kf_ln10, kd_ln10);
  int k = 0;
  const multi_float<Terms, Real> e = exp_split<Terms>(mul_any<Terms + 1>(xc.v, ln10.v), &k);
  return scale(e + Real(1), k);
}

template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> log(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const bool ok = (x.v[0] > Real(0)) & (x.v[0] < inf<Real>());
  const multi_float<Terms, Real> xs = choose(ok, x, multi_float<Terms, Real>(Real(1)));
  // The estimate: log x0 corrected by x1 / x0 to first order (near 1, x1 decides).
  const Real y0 = log0(xs.v[0]) + (Terms > 1 ? xs.v[Terms > 1 ? 1 : 0] / xs.v[0] : Real(0));
  const multi_float<Terms, Real> y = log_newton<Terms, 0, false>(xs, multi_float<Terms, Real>(y0));
  // NOLINTNEXTLINE(readability-avoid-nested-conditional-operator): other forms change the shader code.
  const Real bad = x.v[0] == Real(0) ? -inf<Real>() : x.v[0] > Real(0) ? x.v[0] : nan<Real>();
  return choose(ok, y, multi_float<Terms, Real>(bad));
}
// Where the leading term of x is -1, the next one tells which side of -1 x is on.
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr bool above_minus_one(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const Real next = Terms > 1 ? x.v[Terms > 1 ? 1 : 0] : Real(0);
  return (x.v[0] > Real(-1)) | ((x.v[0] == Real(-1)) & (next > Real(0)));
}
// Not log0(1 + x0): near -1 and near 0, x1 and what 1 + x0 rounds off decide much of the estimate.
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr Real log1p0(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  Real err;
  Real l;
  const Real s = two_sum(Real(1), x.v[0], &err);
  const Real u0 = two_sum(s, err + (Terms > 1 ? x.v[Terms > 1 ? 1 : 0] : Real(0)), &l);
  return log0(u0) + l / u0;
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> log1p_result(const multi_float<Terms, Real>& x, bool above, bool ok, const multi_float<Terms, Real>& y)
    AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const bool at = (x.v[0] == Real(-1)) & ((Terms > 1 ? x.v[Terms > 1 ? 1 : 0] : Real(0)) == Real(0));
  const Real elsewhere = above ? x.v[0] : nan<Real>();
  const Real bad = at ? -inf<Real>() : elsewhere;
  return choose(ok, y, multi_float<Terms, Real>(bad));
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> log1p(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const bool above = above_minus_one(x);
  const bool ok = above & (x.v[0] < inf<Real>());
  const multi_float<Terms, Real> xs = choose(ok, x, multi_float<Terms, Real>(Real(0)));
  return log1p_result(x, above, ok, log_newton<Terms, 0, true>(xs, multi_float<Terms, Real>(log1p0(xs))));
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> log2(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const multi_float<Terms, Real> l = details::log(x);
  return choose(l.v[0] - l.v[0] == Real(0), result(mul_any<Terms>(l.v, from_tables<Terms, Real>(kf_log2e, kd_log2e).v)), l);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> log10(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const multi_float<Terms, Real> l = details::log(x);
  return choose(l.v[0] - l.v[0] == Real(0), result(mul_any<Terms>(l.v, from_tables<Terms, Real>(kf_log10e, kd_log10e).v)), l);
}
// pow next to 1, for float terms: below |x - 1| = 2^-B, log x in N + 1 terms loses an absolute
// 2^-119.5 or so, whatever |log x| (the low terms of the products fall below the normal range), and
// y = E / log x carries that beyond 1/16 of a unit for |E| up to 88. There pow takes
// E = (y t) (log1p(t) / t), t = x - 1.
// Not for double: there the low terms of log x leave the normal range only where those of t^2
// have left it already, and the products (fma) split nothing. One float term is never so near 1.
template<int Terms>
struct pow_near {
  // 2^-126, 2^-119.5, 88 < 2^7 and 1/16 of a unit: at least 12, as five terms lose more than that
  // everywhere (see the top).
  static constexpr int bound0 = 126 - 7 - 7 - 4 - (24 * Terms);
  static constexpr int bound = bound0 < 12 ? 12 : bound0; // B
  static constexpr int bits = (24 * Terms) + 4 + 7 + 4;     // 1/16 of a unit, |E| < 2^7, the degree
                                                          // + 1 roundings
  AOARASHI_HOST_DEVICE static constexpr int find_degree() AOARASHI_AMP {
    int d = 0;
    for(;; ++d) {
      int lg = 0;
      for(int v = d + 2; v > 1; v /= 2)
        ++lg;
      if((bound * (d + 1)) + lg >= bits)
        return d;
    }
  }
  static constexpr int degree = find_degree();
  AOARASHI_HOST_DEVICE static constexpr int terms(int j) AOARASHI_AMP {
    const int k = (bits - (bound * j) + 23) / 24;
    if(k < 1)
      return 1;
    return k > Terms + 1 ? Terms + 1 : k;
  }
};
template<int Terms, int Degree>
AOARASHI_HOST_DEVICE constexpr multi_float<pow_near<Terms>::terms(Degree), float> log1p_ratio(const multi_float<Terms, float>& t) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  constexpr int coefficient_terms = pow_near<Terms>::terms(Degree);
  static_assert(pow_near<Terms>::degree < sizeof(kf_inv_succ) / sizeof(kf_inv_succ[0]), "the table of 1 / (k + 1) is too short for this N");
  multi_float<coefficient_terms, float> c;
  AOARASHI_UNROLL
  for(int k = 0; k < coefficient_terms; ++k)
    c.v[k] = Degree % 2 != 0 ? -kf_inv_succ[Degree][k] : kf_inv_succ[Degree][k];
  if constexpr(Degree == pow_near<Terms>::degree) {
    return c;
  }
  else {
    // t times the rest is 2^-B of c: the terms of the rest are enough.
    constexpr int rest_terms = pow_near<Terms>::terms(Degree + 1);
    return add_any<coefficient_terms>(c.v, mul_any<rest_terms>(take<rest_terms>(t).v, log1p_ratio<Terms, Degree + 1>(t).v).v);
  }
}
// log and the product in N + 1 terms, so that the error of x^y stays below an ulp of N terms while
// |y log x| is below 2^p.
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms + 1, Real> pow_exponent(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const multi_float<Terms + 1, Real> e = mul_any<Terms + 1>(take<Terms + 1>(y).v, details::log(take<Terms + 1>(x)).v);
  if constexpr(! std::is_same_v<Real, float> || Terms == 1) {
    return e;
  }
  else {
    const multi_float<Terms, float> t = x - 1.0f;
    multi_float<Terms + 1, float> et = mul_any<Terms + 1>(y.v, t.v);
    if constexpr(pow_near<Terms>::degree > 0)
      et = mul_any<Terms + 1>(et.v, log1p_ratio<Terms, 0>(t).v);
    return choose(abs(t.v[0]) < pow2(0.0f, -pow_near<Terms>::bound), et, e);
  }
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> pow_result(
    const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y, const multi_float<Terms, Real>& r) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const bool zero = x.v[0] == Real(0);
  const multi_float<Terms, Real> at_zero(y.v[0] > Real(0) ? Real(0) : inf<Real>());
  // x^0 = 1 for every x, as in C.
  return choose(y.v[0] == Real(0), multi_float<Terms, Real>(Real(1)), choose(zero, at_zero, r));
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> pow(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  int k = 0;
  const multi_float<Terms, Real> e = exp_split<Terms>(pow_exponent(x, y), &k);
  return pow_result(x, y, scale(e + Real(1), k));
}

// Near overflow, e^|x| / 2 is scaled from the reduced exponential by 2^(k - 1): e^|x| itself would
// overflow first.
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> sinh(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const bool neg = x.v[0] < Real(0);
  const bool big = (neg ? -x.v[0] : x.v[0]) > Real((Terms * precision<Real>() + 2) * 0.7);
  const multi_float<Terms, Real> a = choose(neg, -x, x);
  int k = 0;
  const multi_float<Terms, Real> m = exp_split<Terms>(a, &k);
  const multi_float<Terms, Real> e = scale(m, k) + (scale(multi_float<Terms, Real>(Real(1)), k) - Real(1));
  const multi_float<Terms, Real> ec = choose(big, multi_float<Terms, Real>(Real(0)), e);
  const multi_float<Terms, Real> s = choose(big, scale(m + Real(1), k - 1), mul_pow2(e + ec / (ec + Real(1)), Real(0.5)));
  return choose(neg, -s, s);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> cosh(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const bool big = (x.v[0] < Real(0) ? -x.v[0] : x.v[0]) > Real((Terms * precision<Real>() + 2) * 0.7);
  int k = 0;
  const multi_float<Terms, Real> p = exp_split<Terms>(choose(x.v[0] < Real(0), -x, x), &k) + Real(1);
  const multi_float<Terms, Real> h = scale(p, k - 1);
  return choose(big, h, h + scale(Real(1) / p, -k - 1));
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> tanh(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const bool neg = x.v[0] < Real(0);
  const Real limit = Real((Terms * precision<Real>() + 2) * 0.35);
  const multi_float<Terms, Real> a = choose(neg, -x, x);
  const multi_float<Terms, Real> e = details::expm1(mul_pow2(choose(a.v[0] > limit, multi_float<Terms, Real>(limit), a), Real(2)));
  const multi_float<Terms, Real> t = choose(a.v[0] > limit, multi_float<Terms, Real>(Real(1)), e / (e + Real(2)));
  return choose(neg, -t, t);
}

}  // namespace details

// NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define AOARASHI_FUNCTION(NAME) \
  template<int Terms, typename Real> \
  AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> NAME(const multi_float<Terms, Real>& x) AOARASHI_AMP { \
    AOARASHI_PREAMBLE \
    details::check_terms<Terms, Real>(); \
    return details::NAME(x); \
  }
AOARASHI_FUNCTION(exp)
AOARASHI_FUNCTION(expm1)
AOARASHI_FUNCTION(exp2)
AOARASHI_FUNCTION(exp10)
AOARASHI_FUNCTION(log)
AOARASHI_FUNCTION(log1p)
AOARASHI_FUNCTION(log2)
AOARASHI_FUNCTION(log10)
AOARASHI_FUNCTION(sinh)
AOARASHI_FUNCTION(cosh)
AOARASHI_FUNCTION(tanh)
#undef AOARASHI_FUNCTION
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> pow(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  details::check_terms<Terms, Real>();
  return details::pow(x, y);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> pow(const multi_float<Terms, Real>& x, Real y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return pow(x, multi_float<Terms, Real>(y));
}

template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr void sincos(const multi_float<Terms, Real>& x, multi_float<Terms, Real>* sp, multi_float<Terms, Real>* cp) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  details::check_terms<Terms, Real>();
  int q = 0;
  multi_float<Terms, Real> s;
  multi_float<Terms, Real> cm;
  details::sin_cos_reduced(details::rem_pio2<Terms>(x, &q), &s, &cm);
  const multi_float<Terms, Real> c = cm + Real(1);
  const bool odd = (static_cast<unsigned>(q) & 1u) != 0u;
  const multi_float<Terms, Real> a = details::choose(odd, c, s);
  const multi_float<Terms, Real> b = details::choose(odd, -s, c);
  *sp = details::choose((static_cast<unsigned>(q) & 2u) != 0u, -a, a);
  *cp = details::choose((static_cast<unsigned>(q) & 2u) != 0u, -b, b);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> sin(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  multi_float<Terms, Real> s;
  multi_float<Terms, Real> c;
  sincos(x, &s, &c);
  return s;
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> cos(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  multi_float<Terms, Real> s;
  multi_float<Terms, Real> c;
  sincos(x, &s, &c);
  return c;
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> tan(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  details::check_terms<Terms, Real>();
  int q = 0;
  multi_float<Terms, Real> s;
  multi_float<Terms, Real> cm;
  details::sin_cos_reduced(details::rem_pio2<Terms>(x, &q), &s, &cm);
  const multi_float<Terms, Real> c = cm + Real(1);
  const bool odd = (static_cast<unsigned>(q) & 1u) != 0u;
  return details::choose(odd, -c, s) / details::choose(odd, s, c);
}

namespace details {
AOARASHI_HOST_DEVICE constexpr float half_ulp(float x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const unsigned e = __builtin_bit_cast(unsigned, x) & 0x7f800000u;
  return __builtin_bit_cast(float, e > (24u << 23u) ? e - (24u << 23u) : 0u);
}
AOARASHI_HOST_DEVICE constexpr double half_ulp(double x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const unsigned e = double_hi(x) & 0x7ff00000u;
  return make_double(0u, e > (53u << 20u) ? e - (53u << 20u) : 0u);
}
// Where t is a power of two half an ulp of the term before and d has its sign, the ulp of t + d
// would be two units: the term before takes the whole ulp (2 t), and the N-th term is d - t, below
// the power of two. The term before may then overlap its own, up to the first: hence the second
// nonoverlapping.
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> round(const multi_float<Terms + 1, Real>& xs) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const multi_float<Terms + 1, Real> x = nonoverlapping(xs);
  multi_float<Terms, Real> r = take<Terms>(x);
  const Real t = x.v[Terms - 1];
  const Real d = x.v[Terms];
  if constexpr(Terms == 1) {
    r.v[0] = t + d;
    return r;
  }
  else {
    const bool carry = (abs(t) == half_ulp(x.v[Terms - 2])) & (d != Real(0)) & ((t < Real(0)) == (d < Real(0)));
    r.v[Terms - 2] = carry ? x.v[Terms - 2] + mul_rn(Real(2), t) : x.v[Terms - 2];
    r.v[Terms - 1] = carry ? d - t : t + d;
    return nonoverlapping(r);
  }
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms + 1, Real> quotient_p(const multi_float<Terms + 1, Real>& x, const multi_float<Terms + 1, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const multi_float<Terms, Real> q = take<Terms>(x) / take<Terms>(y);
  const multi_float<Terms + 1, Real> r = x - mul_any<Terms + 1>(y.v, q.v);
  const Real c[1] = {r.v[0] / y.v[0]};
  return add_any<Terms + 1>(q.v, c);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms + 1, Real> expm1_reduced_p(const multi_float<Terms + 1, Real>& r) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  constexpr int bits = Terms * precision<Real>() + 6;
  constexpr int halvings = series_halvings(0.35, 1, 1, bits, true);
  constexpr int degree = series_degree(0.35, halvings, 1, 1, bits, true) + 1;
  static_assert(degree <= inv_fact_last, "the table of 1 / k! is too short for this N");
  const bool unscaled = abs(r.v[0]) < mul_rn(Real(0.35), pow2(Real(), -halvings));
  const multi_float<Terms + 1, Real> a = mul_pow2(r, unscaled ? Real(1) : pow2(Real(), -halvings));
  const multi_float<Terms, Real> an = take<Terms>(a);
  multi_float<Terms, Real> p = inv_fact<Terms, Real>(degree, false);
  AOARASHI_UNROLL
  for(int j = degree - 1; j >= 2; --j)
    p = times(p, an) + inv_fact<Terms, Real>(j, false);
  multi_float<Terms + 1, Real> e = add_any<Terms + 1>(a.v, times(times(p, an), an).v);
  AOARASHI_UNROLL
  for(int i = 0; i < halvings; ++i) {
    const multi_float<Terms, Real> en = take<Terms>(e);
    e = choose(unscaled, e, add_any<Terms + 1>(mul_pow2(e, Real(2)).v, times(en, en).v));
  }
  return e;
}
template<int Terms, int InputTerms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms + 1, Real> exp_split_p(const multi_float<InputTerms, Real>& x, int* k) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const multi_float<InputTerms, Real> xc = exp_clamp(x, Real(1));
  const Real kf = rint(mul_rn(xc.v[0], Real(std::numbers::log2e)));
  const Real m[1] = {-kf};
  const multi_float<Terms + 2, Real> ln2 = from_tables<Terms + 2, Real>(kf_ln2, kd_ln2);
  *k = to_int(kf);
  return expm1_reduced_p<Terms>(add_any<Terms + 1>(xc.v, mul_any<Terms + 2>(ln2.v, m).v));
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> exp_p(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  int k = 0;
  const multi_float<Terms + 1, Real> e = exp_split_p<Terms>(x, &k);
  return scale(round<Terms>(e + Real(1)), k);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> exp2_p(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const multi_float<Terms, Real> xc = exp_clamp(x, Real(std::numbers::log2e));
  const Real kf = rint(xc.v[0]);
  const multi_float<Terms + 1, Real> ln2 = from_tables<Terms + 1, Real>(kf_ln2, kd_ln2);
  return scale(round<Terms>(expm1_reduced_p<Terms>(mul_any<Terms + 1>((xc - kf).v, ln2.v)) + Real(1)), to_int(kf));
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> exp10_p(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const multi_float<Terms, Real> xc = exp_clamp(x, Real(std::numbers::log10e));
  const multi_float<Terms + 1, Real> ln10 = from_tables<Terms + 1, Real>(kf_ln10, kd_ln10);
  int k = 0;
  const multi_float<Terms + 1, Real> e = exp_split_p<Terms>(mul_any<Terms + 1>(xc.v, ln10.v), &k);
  return scale(round<Terms>(e + Real(1)), k);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms + 1, Real> expm1_scaled(const multi_float<Terms + 1, Real>& e, int k) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return scale(e, k) + (scale(multi_float<Terms + 1, Real>(Real(1)), k) - Real(1));
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> expm1_p(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  int k = 0;
  const multi_float<Terms + 1, Real> e = exp_split_p<Terms>(x, &k);
  const bool big = x.v[0] > Real((Terms * precision<Real>() + 2) * 0.7);
  return choose(big, scale(round<Terms>(e + Real(1)), k), round<Terms>(expm1_scaled<Terms>(e, k)));
}
// log_newton; the last step, with u e = e + (u - 1) e, in N + 1 terms: the product (or x e) is up
// to 0.4 times the result.
template<int Terms, int Step, bool Log1p, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms + 1, Real> log_newton_p(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  if constexpr(Step + 1 < log_steps<Real>(Terms)) {
    constexpr int step_terms = log_terms<Real>(Terms, Step);
    constexpr bool fast2 = step_terms < Terms;
    const multi_float<step_terms, Real> xk = take<step_terms>(x);
    const multi_float<step_terms, Real> yk = take<step_terms>(y);
    int k = 0;
    const multi_float<step_terms, Real> e = exp_split<step_terms, fast2>(-yk, &k);
    const multi_float<step_terms, Real> u = scale(Log1p ? take<step_terms>(x + Real(1)) : xk, k);
    multi_float<step_terms, Real> t = (u - Real(1)) + times<fast2>(u, e);
    if constexpr(Log1p)
      t = choose(k == 0, (xk + e) + times<fast2>(xk, e), t);
    return log_newton_p<Terms, Step + 1, Log1p>(x, take<Terms>(yk + t));
  }
  else {
    int k = 0;
    const multi_float<Terms + 1, Real> e = exp_split_p<Terms>(-y, &k);
    const multi_float<Terms + 1, Real> xx = take<Terms + 1>(x);
    const multi_float<Terms + 1, Real> v = scale(Log1p ? xx + Real(1) : xx, k) - Real(1);
    const multi_float<Terms + 1, Real> w = Log1p ? choose(k == 0, xx, v) : v;
    const multi_float<Terms + 1, Real> t = (w + e) + mul_any<Terms + 1>(w.v, e.v);
    return add_any<Terms + 1>(y.v, t.v);
  }
}
template<bool Scaled, int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> log_p(const multi_float<Terms, Real>& x, const multi_float<Terms + 1, Real>& c) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const bool ok = (x.v[0] > Real(0)) & (x.v[0] < inf<Real>());
  const multi_float<Terms, Real> xs = choose(ok, x, multi_float<Terms, Real>(Real(1)));
  const Real y0 = log0(xs.v[0]) + xs.v[1] / xs.v[0];
  multi_float<Terms + 1, Real> y = log_newton_p<Terms, 0, false>(xs, multi_float<Terms, Real>(y0));
  // The product as precise_multiply's: strongly nonoverlapping, so that dropping its last term rounds;
  // on y 2^((N + 1) p) where |y| < 2^-p, so that no partial product of its low terms flushes.
  if constexpr(Scaled) {
    const bool lift = abs(y.v[0]) < pow2(Real(), -precision<Real>());
    // Not conditional expressions: clang computes both arms of one whose arms are constant
    // expressions and selects, which reordered nanoha's shader code here.
    Real s = Real(1);
    Real t = Real(1);
    if(lift)
      s = pow2(Real(), (Terms + 1) * precision<Real>());
    if(lift)
      t = pow2(Real(), -(Terms + 1) * precision<Real>());
    y = mul_pow2(precise_mul<Terms + 1>(mul_pow2(y, s).v, c.v), t);
  }
  // NOLINTNEXTLINE(readability-avoid-nested-conditional-operator): other forms change the shader code.
  const Real bad = x.v[0] == Real(0) ? -inf<Real>() : x.v[0] > Real(0) ? x.v[0] : nan<Real>();
  return choose(ok, round<Terms>(y), multi_float<Terms, Real>(bad));
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> log_p(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return log_p<false>(x, multi_float<Terms + 1, Real>(Real(1)));
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> log2_p(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return log_p<true>(x, from_tables<Terms + 1, Real>(kf_log2e, kd_log2e));
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> log10_p(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return log_p<true>(x, from_tables<Terms + 1, Real>(kf_log10e, kd_log10e));
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> log1p_p(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const bool above = above_minus_one(x);
  const bool ok = above & (x.v[0] < inf<Real>());
  const multi_float<Terms, Real> xs = choose(ok, x, multi_float<Terms, Real>(Real(0)));
  return log1p_result(x, above, ok, round<Terms>(log_newton_p<Terms, 0, true>(xs, multi_float<Terms, Real>(log1p0(xs)))));
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> pow_p(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  int k = 0;
  const multi_float<Terms + 1, Real> e = exp_split_p<Terms>(pow_exponent(x, y), &k);
  return pow_result(x, y, scale(round<Terms>(e + Real(1)), k));
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> sinh_p(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const bool neg = x.v[0] < Real(0);
  const bool big = (neg ? -x.v[0] : x.v[0]) > Real((Terms * precision<Real>() + 2) * 0.7);
  int k = 0;
  const multi_float<Terms + 1, Real> m = exp_split_p<Terms>(choose(neg, -x, x), &k);
  const multi_float<Terms + 1, Real> e = choose(big, multi_float<Terms + 1, Real>(Real(0)), expm1_scaled<Terms>(m, k));
  const multi_float<Terms + 1, Real> t = e + quotient_p<Terms>(e, e + Real(1));
  const multi_float<Terms, Real> s = choose(big, scale(round<Terms>(m + Real(1)), k - 1), mul_pow2(round<Terms>(t), Real(0.5)));
  return choose(neg, -s, s);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> cosh_p(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const bool neg = x.v[0] < Real(0);
  const bool big = (neg ? -x.v[0] : x.v[0]) > Real((Terms * precision<Real>() + 2) * 0.7);
  int k = 0;
  const multi_float<Terms + 1, Real> p = exp_split_p<Terms>(choose(neg, -x, x), &k) + Real(1);
  const multi_float<Terms + 1, Real> q = quotient_p<Terms>(multi_float<Terms + 1, Real>(Real(1)), p);
  return choose(big, scale(round<Terms>(p), k - 1), round<Terms>(add_any<Terms + 1>(scale(p, k - 1).v, scale(q, -k - 1).v)));
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> tanh_p(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const bool neg = x.v[0] < Real(0);
  const Real limit = Real((Terms * precision<Real>() + 2) * 0.35);
  const multi_float<Terms, Real> a = choose(neg, -x, x);
  const bool one = a.v[0] > limit;
  int k = 0;
  const multi_float<Terms + 1, Real> m = exp_split_p<Terms>(mul_pow2(choose(one, multi_float<Terms, Real>(limit), a), Real(2)), &k);
  const multi_float<Terms + 1, Real> e = expm1_scaled<Terms>(m, k);
  const multi_float<Terms, Real> t = choose(one, multi_float<Terms, Real>(Real(1)), round<Terms>(quotient_p<Terms>(e, e + Real(2))));
  return choose(neg, -t, t);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr void sin_cos_reduced_p(const multi_float<Terms + 1, Real>& r, multi_float<Terms + 1, Real>* s, multi_float<Terms + 1, Real>* c)
    AOARASHI_AMP {
  AOARASHI_PREAMBLE
  constexpr int bits = Terms * precision<Real>() + 6;
  constexpr int halvings = series_halvings(0.786, 1, 2, bits, true);
  constexpr int degree_sin = series_degree(0.786, halvings, 1, 2, bits, true);
  constexpr int degree_cos = series_degree(0.786, halvings, 2, 2, bits, true);
  static_assert(degree_sin < 1000 && degree_cos < 1000, "the table of 1 / k! is too short for this N");
  const bool unscaled = abs(r.v[0]) < mul_rn(Real(0.786), pow2(Real(), -halvings));
  const multi_float<Terms + 1, Real> a = mul_pow2(r, unscaled ? Real(1) : pow2(Real(), -halvings));
  const multi_float<Terms + 1, Real> zz = mul_any<Terms + 1>(a.v, a.v);
  const multi_float<Terms, Real> an = take<Terms>(a);
  const multi_float<Terms, Real> z = take<Terms>(zz);
  multi_float<Terms, Real> ps = inv_fact<Terms, Real>((2 * degree_sin) + 1, degree_sin % 2 != 0);
  AOARASHI_UNROLL
  for(int j = degree_sin - 1; j >= 1; --j)
    ps = times(ps, z) + inv_fact<Terms, Real>((2 * j) + 1, j % 2 != 0);
  multi_float<Terms, Real> pc = inv_fact<Terms, Real>((2 * degree_cos) + 2, degree_cos % 2 == 0);
  AOARASHI_UNROLL
  for(int j = degree_cos - 1; j >= 1; --j)
    pc = times(pc, z) + inv_fact<Terms, Real>((2 * j) + 2, j % 2 == 0);
  multi_float<Terms + 1, Real> sn = add_any<Terms + 1>(a.v, times(times(ps, z), an).v);
  multi_float<Terms + 1, Real> cm = add_any<Terms + 1>(mul_pow2(zz, Real(-0.5)).v, times(times(pc, z), z).v);
  AOARASHI_UNROLL
  for(int i = 0; i < halvings; ++i) {
    const multi_float<Terms, Real> s1 = take<Terms>(sn);
    const multi_float<Terms, Real> c1 = take<Terms>(cm);
    sn = choose(unscaled, sn, add_any<Terms + 1>(mul_pow2(sn, Real(2)).v, mul_pow2(times(s1, c1), Real(2)).v));
    cm = choose(unscaled, cm, add_any<Terms + 1>(mul_pow2(cm, Real(4)).v, mul_pow2(times(c1, c1), Real(2)).v));
  }
  *s = sn;
  *c = cm;
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr void sin_cos_p(const multi_float<Terms, Real>& x, multi_float<Terms + 1, Real>* a, multi_float<Terms + 1, Real>* b, int* q) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  multi_float<Terms + 1, Real> s;
  multi_float<Terms + 1, Real> cm;
  sin_cos_reduced_p<Terms>(rem_pio2<Terms + 1>(x, q), &s, &cm);
  const multi_float<Terms + 1, Real> c = cm + Real(1);
  const bool odd = (static_cast<unsigned>(*q) & 1u) != 0u;
  *a = choose(odd, c, s);
  *b = choose(odd, -s, c);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> tan_p(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  int q = 0;
  multi_float<Terms + 1, Real> a;
  multi_float<Terms + 1, Real> b;
  sin_cos_p(x, &a, &b, &q);
  return round<Terms>(quotient_p<Terms>(a, b));
}
// Whether precise_ takes the steps in N + 1 terms: one term is T's own function, and five float
// terms are left out (see the top).
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr bool precise_steps() AOARASHI_AMP {
  return Terms > 1 && Terms < (std::is_same_v<Real, double> ? 9 : 5);
}
}  // namespace details
#define AOARASHI_PRECISE(NAME) \
  template<int Terms, typename Real> \
  AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> precise_##NAME(const multi_float<Terms, Real>& x) AOARASHI_AMP { \
    AOARASHI_PREAMBLE \
    details::check_terms<Terms, Real>(); \
    if constexpr(details::precise_steps<Terms, Real>()) \
      return details::NAME##_p(x); \
    else \
      return aoarashi::NAME(x); \
  }
AOARASHI_PRECISE(exp)
AOARASHI_PRECISE(expm1)
AOARASHI_PRECISE(exp2)
AOARASHI_PRECISE(exp10)
AOARASHI_PRECISE(log)
AOARASHI_PRECISE(log1p)
AOARASHI_PRECISE(log2)
AOARASHI_PRECISE(log10)
AOARASHI_PRECISE(tan)
AOARASHI_PRECISE(sinh)
AOARASHI_PRECISE(cosh)
AOARASHI_PRECISE(tanh)
#undef AOARASHI_PRECISE
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> precise_pow(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  details::check_terms<Terms, Real>();
  if constexpr(details::precise_steps<Terms, Real>())
    return details::pow_p(x, y);
  else
    return pow(x, y);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> precise_pow(const multi_float<Terms, Real>& x, Real y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return precise_pow(x, multi_float<Terms, Real>(y));
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr void precise_sincos(const multi_float<Terms, Real>& x, multi_float<Terms, Real>* sp, multi_float<Terms, Real>* cp) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  details::check_terms<Terms, Real>();
  if constexpr(details::precise_steps<Terms, Real>()) {
    int q = 0;
    multi_float<Terms + 1, Real> a;
    multi_float<Terms + 1, Real> b;
    details::sin_cos_p(x, &a, &b, &q);
    const multi_float<Terms, Real> s = details::round<Terms>(a);
    const multi_float<Terms, Real> c = details::round<Terms>(b);
    *sp = details::choose((static_cast<unsigned>(q) & 2u) != 0u, -s, s);
    *cp = details::choose((static_cast<unsigned>(q) & 2u) != 0u, -c, c);
  }
  else {
    sincos(x, sp, cp);
  }
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> precise_sin(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  multi_float<Terms, Real> s;
  multi_float<Terms, Real> c;
  precise_sincos(x, &s, &c);
  return s;
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> precise_cos(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  multi_float<Terms, Real> s;
  multi_float<Terms, Real> c;
  precise_sincos(x, &s, &c);
  return c;
}

} // namespace aoarashi::inline v0
// NOLINTEND(*-avoid-c-arrays)

#undef AOARASHI_PREAMBLE
#undef AOARASHI_UNROLL
#ifdef __clang__
#pragma clang diagnostic pop
#if ! defined(__CUDA_ARCH__) && ! defined(__HIP_DEVICE_COMPILE__) && ! defined(__SYCL_DEVICE_ONLY__)
#pragma float_control(pop)
#endif
#elif defined(_MSC_VER)
#pragma float_control(pop)
#elif ! defined(__NVCC__)
#pragma GCC pop_options
#endif

#endif  // AOARASHI_MULTI_FLOAT_MATH_H
