// Finite values in the normal range. A value below the smallest normal number L (2^-126 for float,
// 2^-1022 for double) flushes to zero on the accelerator (float; double on some), and the
// error-free transformations are exact but for values below L. Near L a result is off by a few
// times min(L, u) more, u an ulp of T of its size (of the larger operand, for sums); one below L
// may be zero. Results below (1 - 2^-22) 2^128 ((1 - 2^-51) 2^1024 for double) are finite; larger
// ones may overflow. A conversion of an infinity or a NaN, or of a value beyond the largest of N
// terms, gives an infinity (or the NaN) as the first term and zeros; operations on such values give
// unspecified terms. Terms set directly must be strongly nonoverlapping: x[k-1] + x[k] rounds to
// x[k-1] (sum_of makes such terms from any values).
//
// The quotients, square roots and functions take precise_multiply's product without its passes of
// TwoSum: for three and four terms it is then strongly nonoverlapping all but rarely (a tie rounded
// the other way), which has not shown in the errors of the sums that take it.
#ifndef AOARASHI_MULTI_FLOAT_H
#define AOARASHI_MULTI_FLOAT_H

#if (defined(_MSVC_LANG) ? _MSVC_LANG : __cplusplus) < 202002L
#error "aoarashi needs C++20 or later"
#endif

#include <concepts>
#include <cstdint>
#include <type_traits>
#if defined(_MSC_VER) && ! defined(__clang__)
#include <cmath>
#endif

// Not __host__ and __device__: clang compiles CUDA and HIP without their headers too, where those
// are not defined.
#ifdef __NANOHA_CXX_AMP__
#define AOARASHI_AMP restrict(cpu, amp)
#define AOARASHI_CPU restrict(cpu)
#else
#define AOARASHI_AMP
#define AOARASHI_CPU
#endif
#if defined(__CUDACC__) || defined(__CUDA__) || defined(__HIP__)
#define AOARASHI_HOST_DEVICE __attribute__((host, device))
#define AOARASHI_HOST __attribute__((host))
#else
#define AOARASHI_HOST_DEVICE
#define AOARASHI_HOST
#endif
// The constant tables: in nvcc's device pass __device__ variables, the only ones that device code
// may index at run time (of internal linkage, as nvcc requires without separate compilation).
#if defined(__NVCC__) && defined(__CUDA_ARCH__)
#define AOARASHI_TABLE static __device__ constexpr
#else
#define AOARASHI_TABLE inline constexpr
#endif

// AOARASHI_PREAMBLE starts the body of every function that computes with values of T (not of those
// that count terms or the degrees of series, which the headers evaluate as constants).
#ifdef __clang__
// Exact roundings on the cpu side under /fp:fast too (the device pass compiles without fast-math),
// and no product fused into a sum, both undone at the end. The GPU targets of CUDA, HIP and SYCL
// have no float_control to undo them: in CUDA mul_rn keeps its products apart itself; in HIP and
// SYCL AOARASHI_PREAMBLE, which starts every function body, puts a contract(off) there, which ends
// with the body (in mul_rn alone it would let a negation or a sum outside it be folded into its
// product).
#if ! defined(__CUDA_ARCH__) && ! defined(__HIP_DEVICE_COMPILE__) && ! defined(__SYCL_DEVICE_ONLY__)
#pragma float_control(precise, on, push)
#pragma clang fp contract(off)
#define AOARASHI_PREAMBLE
#elif defined(__CUDA_ARCH__)
#define AOARASHI_PREAMBLE
#else
#define AOARASHI_PREAMBLE _Pragma("clang fp contract(off)")
#endif
// The loops of the 9-term products in the precise functions on double exceed host clang's threshold
// for a full unroll; they stay loops, which only costs time.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#define AOARASHI_UNROLL _Pragma("unroll")
#elif defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#if defined(_M_FP_FAST)
// /fp:fast leaves float results unrounded in constant evaluation, float_control or not: there
// AOARASHI_PREAMBLE ends it, at a function that is not constexpr.
#define AOARASHI_PREAMBLE ::aoarashi::details::constant_evaluation_is_inexact_under_fp_fast();
#else
#define AOARASHI_PREAMBLE
#endif
#define AOARASHI_UNROLL
#elif defined(__NVCC__)
#define AOARASHI_PREAMBLE
#define AOARASHI_UNROLL _Pragma("unroll")
#else
// g++ fuses products into sums by default (-ffp-contract=fast), in ISO C++ too, and -ffast-math
// would reorder the sums and drop the roundings that the algorithms take. Functions under other
// optimization options than their caller's are not inlined into it.
#pragma GCC push_options
#pragma GCC optimize("no-fast-math", "fp-contract=off")
#define AOARASHI_PREAMBLE
#define AOARASHI_UNROLL _Pragma("GCC unroll 64")
#endif

#ifdef __NANOHA_CXX_AMP__
extern "C" {
unsigned __cdecl __nanoha_dxbc_double_lo(double x) restrict(amp) __attribute__((const));
unsigned __cdecl __nanoha_dxbc_double_hi(double x) restrict(amp) __attribute__((const));
double __cdecl __nanoha_dxbc_make_double(unsigned lo, unsigned hi) restrict(amp) __attribute__((const));
}
#endif

// The version, for code that needs this one to name: aoarashi::v0::exp does not compile with another. A
// new one with every change that such code would notice, of the results too.
// NOLINTBEGIN(*-avoid-c-arrays): amp code cannot call the functions of std::array.
namespace aoarashi::inline v0 {

namespace details {

#if defined(_MSC_VER) && ! defined(__clang__) && defined(_M_FP_FAST)
// A template: MSVC rejects a function that is not and cannot give a constant (C3615).
AOARASHI_HOST_DEVICE inline void fp_fast() {}
template<int = 0>
AOARASHI_HOST_DEVICE constexpr void constant_evaluation_is_inexact_under_fp_fast() {
  if(__builtin_is_constant_evaluated())
    fp_fast();
}
#endif

// Products of terms go through mul_rn, so that none of them is fused into a sum where a target
// would (a sum or difference fuses only with a product). mul_rn takes its factors by reference, not
// by value, so that it reads them left first as `a * b` does: the Microsoft ABI evaluates the
// arguments of a call from the right, and the order in which they are read decides the order of the
// operands in the shader code. Bit casts are __builtin_bit_cast where they are needed (every target
// compiler has it), not a function: around one, nanoha stopped merging the repeated exponent
// extractions of the logarithms.
template<typename Real>
AOARASHI_HOST_DEVICE constexpr Real mul_rn(const Real& a, const Real& b) AOARASHI_AMP {
  AOARASHI_PREAMBLE
#ifdef __NVCC__
  if(__builtin_is_constant_evaluated()) {
    if constexpr(sizeof(Real) == sizeof(float)) {
      // nvcc's front end refuses a constant expression in which a nonzero result rounds to zero, as
      // the products of the last float terms do: their product in double is exact, so is its rounding.
      const double p = static_cast<double>(a) * static_cast<double>(b);
      return p == 0 || p > 0x1p-150 || p < -0x1p-150 ? static_cast<Real>(p) : p < 0 ? -0.0f : 0.0f;
    }
  }
  else {
#ifdef __CUDA_ARCH__
    // nvcc fuses products into sums whatever the pragmas say; it never fuses these.
    if constexpr(sizeof(Real) == sizeof(float))
      return __fmul_rn(a, b);
    else
      return __dmul_rn(a, b);
#endif
  }
#elif defined(__clang__) && defined(__CUDA_ARCH__)
  // clang's CUDA fuses products into sums by default (-ffp-contract=fast) whatever the pragmas say;
  // it never fuses these.
  if(! __builtin_is_constant_evaluated()) {
    if constexpr(sizeof(Real) == sizeof(float))
      return __nvvm_mul_rn_f(a, b);
    else
      return __nvvm_mul_rn_d(a, b);
  }
#endif
  return a * b;
}
#if defined(_MSC_VER) && ! defined(__clang__) && ! defined(__CUDA_ARCH__)
// MSVC has none of these builtins: the bit patterns, and <cmath> at run time (two_prod does not
// reach fma in constant evaluation there).
AOARASHI_HOST_DEVICE constexpr float abs(float x) AOARASHI_AMP {
  AOARASHI_PREAMBLE return __builtin_bit_cast(float, __builtin_bit_cast(unsigned, x) & 0x7fffffffu);
}
AOARASHI_HOST_DEVICE constexpr double abs(double x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return __builtin_bit_cast(double, __builtin_bit_cast(std::uint64_t, x) & 0x7fffffffffffffffull);
}
AOARASHI_HOST_DEVICE constexpr float sqrt_rn(float x) AOARASHI_AMP;
AOARASHI_HOST_DEVICE constexpr float sqrt(float x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  if(__builtin_is_constant_evaluated())
    return sqrt_rn(x);
  return std::sqrt(x);
}
// Not constexpr: MSVC rejects a constexpr function that can never be a constant expression.
AOARASHI_HOST_DEVICE inline double fma(double a, double b, double c) AOARASHI_AMP {
  AOARASHI_PREAMBLE return std::fma(a, b, c);
}
template<typename Real>
AOARASHI_HOST_DEVICE constexpr Real inf() AOARASHI_AMP {
  AOARASHI_PREAMBLE return static_cast<Real>(__builtin_bit_cast(float, 0x7f800000u));
}
template<typename Real>
AOARASHI_HOST_DEVICE constexpr Real nan() AOARASHI_AMP {
  AOARASHI_PREAMBLE return static_cast<Real>(__builtin_bit_cast(float, 0x7fc00000u));
}
#else
AOARASHI_HOST_DEVICE constexpr float abs(float x) AOARASHI_AMP {
  AOARASHI_PREAMBLE return __builtin_fabsf(x);
}
AOARASHI_HOST_DEVICE constexpr double abs(double x) AOARASHI_AMP {
  AOARASHI_PREAMBLE return __builtin_fabs(x);
}
AOARASHI_HOST_DEVICE constexpr float sqrt_rn(float x) AOARASHI_AMP;
AOARASHI_HOST_DEVICE constexpr float sqrt(float x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  if(__builtin_is_constant_evaluated())
    return sqrt_rn(x);
#ifdef __clang__
  return __builtin_elementwise_sqrt(x);
#else
  return __builtin_sqrtf(x);
#endif
}
AOARASHI_HOST_DEVICE constexpr double fma(double a, double b, double c) AOARASHI_AMP {
  AOARASHI_PREAMBLE
#ifdef __clang__
  return __builtin_elementwise_fma(a, b, c);
#else
  return __builtin_fma(a, b, c);
#endif
}
template<typename Real>
AOARASHI_HOST_DEVICE constexpr Real inf() AOARASHI_AMP {
  AOARASHI_PREAMBLE return static_cast<Real>(__builtin_inff());
}
template<typename Real>
AOARASHI_HOST_DEVICE constexpr Real nan() AOARASHI_AMP {
  AOARASHI_PREAMBLE return static_cast<Real>(__builtin_nanf(""));
}
#endif
// For constant evaluation (clang's builtins are not constant expressions there).
AOARASHI_HOST_DEVICE constexpr float sqrt_rn(float x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  if(x != x || x < 0.0f)
    return nan<float>();
  if(x == 0.0f || x == inf<float>())
    return x;
  const double d = x;
  double s = d > 1.0 ? d : 1.0;
  double t = 0.5 * (s + (d / s));
  while(t < s) {
    s = t;
    t = 0.5 * (s + (d / s));
  }
  auto r = static_cast<float>(s);
  for(;;) {
    const float up = __builtin_bit_cast(float, __builtin_bit_cast(unsigned, r) + 1u);
    const double m = 0.5 * (static_cast<double>(r) + static_cast<double>(up));
    if(m * m >= d)
      break;
    r = up;
  }
  for(;;) {
    const float down = __builtin_bit_cast(float, __builtin_bit_cast(unsigned, r) - 1u);
    const double m = 0.5 * (static_cast<double>(r) + static_cast<double>(down));
    if(m * m <= d)
      break;
    r = down;
  }
  return r;
}

}  // namespace details

template<typename Real>
AOARASHI_HOST_DEVICE constexpr Real two_sum(Real a, Real b, Real* e) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const Real s = a + b;
  const Real bb = s - a;
  *e = (a - (s - bb)) + (b - bb);
  return s;
}
// a + b = s + *e exactly where the exponent of a is not below that of b (or a is zero).
template<typename Real>
AOARASHI_HOST_DEVICE constexpr Real fast_two_sum(Real a, Real b, Real* e) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const Real s = a + b;
  *e = b - (s - a);
  return s;
}
// a b = p + *e exactly, but for what falls below the smallest normal number L (see the top): less
// than 2 min(L, u) is lost, u an ulp of p. Split by a mask, which stays exact whether or not the
// accelerator fuses mad. The exponent of b is moved to a first, so that the low parts stay normal
// wherever |p| >= 2^-102; below that *e is 0. The exponent fields go wrong only where p is not
// finite, and where |p| < 2^-125 or a factor is 0 (or subnormal), where *e is 0 anyway. The work on
// b depends on b alone, so products by one b share it, and for a constant b it is constant.
AOARASHI_HOST_DEVICE constexpr float two_prod(float a, float b, float* e) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const float p = details::mul_rn(a, b);
  if(__builtin_is_constant_evaluated()) {
    // The split makes NaNs from zero factors, which a constant expression must not; the product
    // in double is exact, and so is its error in float where |p| >= 2^-102.
    *e = details::abs(p) < 0x1p-102f ? 0.0f : static_cast<float>((static_cast<double>(a) * static_cast<double>(b)) - static_cast<double>(p));
    return p;
  }
  const unsigned k = (__builtin_bit_cast(unsigned, b) & 0x7f800000u) - 0x3f800000u;
  const float x = __builtin_bit_cast(float, __builtin_bit_cast(unsigned, a) + k);
  const float y = __builtin_bit_cast(float, __builtin_bit_cast(unsigned, b) - k);
  const float xh = __builtin_bit_cast(float, __builtin_bit_cast(unsigned, x) & 0xfffff000u);
  const float xl = x - xh;
  const float yh = __builtin_bit_cast(float, __builtin_bit_cast(unsigned, y) & 0xfffff000u);
  const float yl = y - yh;
  const float r = ((details::mul_rn(xh, yh) - p) + details::mul_rn(xh, yl) + details::mul_rn(xl, yh)) + details::mul_rn(xl, yl);
  *e = details::abs(p) < 0x1p-102f ? 0.0f : r;
  return p;
}
AOARASHI_HOST_DEVICE constexpr double two_prod(double a, double b, double* e) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const double p = details::mul_rn(a, b);
#if defined(__NVCC__) || (defined(_MSC_VER) && ! defined(__clang__))
  if(__builtin_is_constant_evaluated()) {
    // nvcc's front end and MSVC have no fma in constant expressions: Dekker's product there, exact
    // where no factor exceeds 2^995 (beyond, the split overflows and the evaluation fails) and no
    // partial product is below 2^-1022.
    const double ca = details::mul_rn(134217729.0, a), cb = details::mul_rn(134217729.0, b);
    const double ah = ca - (ca - a), al = a - ah, bh = cb - (cb - b), bl = b - bh;
    *e = ((details::mul_rn(ah, bh) - p) + details::mul_rn(ah, bl) + details::mul_rn(al, bh)) + details::mul_rn(al, bl);
    return p;
  }
#endif
  *e = details::fma(a, b, -p);
  return p;
}

template<int Terms, typename Real>
struct multi_float;

namespace details {

// pow2d: -1022 <= k <= 1023. The amp versions have their own constant path: a constant evaluation
// in amp code takes them, and amp code has no 64-bit integer type.
#ifdef __NANOHA_CXX_AMP__
struct words {
  unsigned lo, hi;
};
constexpr unsigned double_hi(double x) restrict(amp) {
  if(__builtin_is_constant_evaluated())
    return __builtin_bit_cast(words, x).hi;
  return __nanoha_dxbc_double_hi(x);
}
constexpr double pow2d(int k) restrict(amp) {
  if(__builtin_is_constant_evaluated())
    return __builtin_bit_cast(double, words{0u, static_cast<unsigned>(k + 1023) << 20u});
  return __nanoha_dxbc_make_double(0u, static_cast<unsigned>(k + 1023) << 20u);
}
#endif
AOARASHI_HOST_DEVICE constexpr unsigned double_hi(double x) AOARASHI_CPU {
  AOARASHI_PREAMBLE return static_cast<unsigned>(__builtin_bit_cast(std::uint64_t, x) >> 32u);
}
AOARASHI_HOST_DEVICE constexpr double pow2d(int k) AOARASHI_CPU {
  AOARASHI_PREAMBLE return __builtin_bit_cast(double, static_cast<std::uint64_t>(k + 1023) << 52u);
}
#ifdef __NANOHA_CXX_AMP__
constexpr unsigned double_lo(double x) restrict(amp) {
  if(__builtin_is_constant_evaluated())
    return __builtin_bit_cast(words, x).lo;
  return __nanoha_dxbc_double_lo(x);
}
constexpr double make_double(unsigned lo, unsigned hi) restrict(amp) {
  if(__builtin_is_constant_evaluated())
    return __builtin_bit_cast(double, words{lo, hi});
  return __nanoha_dxbc_make_double(lo, hi);
}
#endif
AOARASHI_HOST_DEVICE constexpr unsigned double_lo(double x) AOARASHI_CPU {
  AOARASHI_PREAMBLE return static_cast<unsigned>(__builtin_bit_cast(std::uint64_t, x));
}
AOARASHI_HOST_DEVICE constexpr double make_double(unsigned lo, unsigned hi) AOARASHI_CPU {
  AOARASHI_PREAMBLE
  return __builtin_bit_cast(double, static_cast<std::uint64_t>(hi) << 32u | lo);
}

// The double of a finite float, made from its bits: the conversion of a float made from a double
// back to double some drivers fold into that double, precise or not. A subnormal float
// is scaled into the normal range first (the accelerator reads it as zero).
AOARASHI_HOST_DEVICE constexpr double widen(float a) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const bool sub = (__builtin_bit_cast(unsigned, a) & 0x7f800000u) == 0u;
  const unsigned v = __builtin_bit_cast(unsigned, sub ? mul_rn(a, 0x1p64f) : a);
  const unsigned f = v >> 23u & 0xffu;
  const unsigned s = v & 0x80000000u;
  const double d = make_double(f == 0u ? 0u : v << 29u, f == 0u ? s : s | (f + 896u) << 20u | (v >> 3u & 0xfffffu));
  return sub ? mul_rn(d, 0x1p-64) : d;
}

// v 2^n for |n| < 2^20: zero, inf and NaN stay; a result above the normal range is inf of v's sign,
// one below it is rounded once. By the exponent field, not as products of powers of two: a
// driver may multiply such factors first although the products are precise, and 2^64 2^64 overflows
// where 2^128 v does not.
// NOLINTBEGIN(readability-avoid-nested-conditional-operator,readability-implicit-bool-conversion): other forms change the shader code.
AOARASHI_HOST_DEVICE constexpr float add_exp(float v, int n) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const bool sub = (__builtin_bit_cast(unsigned, v) & 0x7f800000u) == 0u;
  const float w = sub ? mul_rn(v, 0x1p24f) : v;
  const int k = sub ? n - 24 : n;
  const auto u = __builtin_bit_cast(unsigned, w);
  const unsigned e = u >> 23u & 0xffu;
  const unsigned s = u & 0x80000000u;
  const int m = static_cast<int>(e) + k;
  const bool low = m < 1;
  const unsigned r = m < -23 ? s : m > 254 ? (s | 0x7f800000u) : u + (static_cast<unsigned>(low ? k + 64 : k) << 23u);
  const auto t = __builtin_bit_cast(float, r);
  return ((e == 0u) | (e == 0xffu)) ? w : low ? mul_rn(t, 0x1p-64f) : t;
}
AOARASHI_HOST_DEVICE constexpr double add_exp(double v, int n) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const bool sub = (double_hi(v) & 0x7ff00000u) == 0u;
  const double w = sub ? mul_rn(v, 0x1p54) : v;
  const int k = sub ? n - 54 : n;
  const unsigned h = double_hi(w);
  const unsigned e = h >> 20u & 0x7ffu;
  const unsigned s = h & 0x80000000u;
  const int m = static_cast<int>(e) + k;
  const bool low = m < 1;
  const unsigned rh = m < -52 ? s : m > 2046 ? (s | 0x7ff00000u) : h + (static_cast<unsigned>(low ? k + 64 : k) << 20u);
  const double t = make_double(((m < -52) | (m > 2046)) ? 0u : double_lo(w), rh);
  return ((e == 0u) | (e == 0x7ffu)) ? w : low ? mul_rn(t, 0x1p-64) : t;
}
// NOLINTEND(readability-avoid-nested-conditional-operator,readability-implicit-bool-conversion)

// sqrt(x) to about the precision of T, for x > 0.
AOARASHI_HOST_DEVICE constexpr float sqrt0(float x) AOARASHI_AMP {
  AOARASHI_PREAMBLE return sqrt(x);
}
AOARASHI_HOST_DEVICE constexpr double sqrt0(double x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  // NOLINTNEXTLINE(bugprone-signed-bitwise): rounds down.
  const int k = (static_cast<int>(double_hi(x) >> 20u & 0x7ffu) - 1023) >> 1u;
  const double m = mul_rn(mul_rn(x, pow2d(-k)), pow2d(-k));
  const auto s0 = static_cast<double>(sqrt(static_cast<float>(m)));
  const double s1 = mul_rn(0.5, s0 + (m / s0));
  const double s2 = mul_rn(0.5, s1 + (m / s1));
  return mul_rn(s2, pow2d(k));
}

AOARASHI_HOST_DEVICE constexpr int pow2_ceil(int n) AOARASHI_AMP {
  int p = 1;
  while(p < n)
    p *= 2;
  return p;
}

template<typename Real>
AOARASHI_HOST_DEVICE constexpr void order(Real& a, Real& b) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const bool swap = abs(a) < abs(b);
  const Real x = swap ? b : a;
  const Real y = swap ? a : b;
  a = x;
  b = y;
}

// Each half of c[Lo..Hi] is sorted by decreasing magnitude.
template<int Lo, int Hi, int Stride, typename Real, int Length>
AOARASHI_HOST_DEVICE constexpr void merge(Real (&c)[Length]) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  constexpr int count = ((Hi - Lo) / Stride) + 1;
  static_assert(pow2_ceil(count) == count, "merge needs a power of two of elements");
  constexpr int step = Stride * 2;
  if constexpr(step < Hi - Lo) {
    merge<Lo, Hi, step>(c);
    merge<Lo + Stride, Hi, step>(c);
    AOARASHI_UNROLL
    for(int i = Lo + Stride; i < Hi - Stride; i += step)
      order(c[i], c[i + Stride]);
  }
  else {
    order(c[Lo], c[Lo + Stride]);
  }
}
template<int Lo, int Hi, typename Real, int Length>
AOARASHI_HOST_DEVICE constexpr void sort(Real (&c)[Length]) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  if constexpr(Hi - Lo >= 1) {
    constexpr int mid = Lo + ((Hi - Lo) / 2);
    sort<Lo, mid>(c);
    sort<mid + 1, Hi>(c);
    merge<Lo, Hi, 1>(c);
  }
}

// x is roughly sorted by decreasing magnitude. Terms of the sum beyond N are dropped.
template<int Terms, int Count, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> renormalize(const Real (&x)[Count]) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  Real e[Count];
  Real s = x[Count - 1];
  AOARASHI_UNROLL
  for(int i = Count - 2; i >= 0; --i)
    s = two_sum(x[i], s, &e[i + 1]);
  e[0] = s;
  multi_float<Terms, Real> r;
  // All ones for the term being built (none once all N are complete): masks, so that each test
  // is one integer and (C++ AMP has no bool arrays).
  int at[Terms] = {-1};
  Real eps = e[0];
  AOARASHI_UNROLL
  for(int i = 1; i < Count; ++i) {
    Real t;
    const Real u = fast_two_sum(eps, e[i], &t);
    const int next = t != Real(0) ? -1 : 0;
    AOARASHI_UNROLL
    for(int k = 0; k < Terms; ++k)
      r.v[k] = (static_cast<unsigned>(next) & static_cast<unsigned>(at[k])) != 0u ? u : r.v[k];
    eps = next != 0 ? t : u;
    AOARASHI_UNROLL
    for(int k = Terms - 1; k > 0; --k)
      at[k] = next != 0 ? at[k - 1] : at[k];
    at[0] = next != 0 ? 0 : at[0];
  }
  AOARASHI_UNROLL
  for(int k = 0; k < Terms; ++k)
    r.v[k] = at[k] != 0 ? eps : r.v[k];
  return r;
}

// a and b are each sorted by decreasing magnitude.
template<int Terms, int TermsA, int TermsB, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> add(const Real (&a)[TermsA], const Real (&b)[TermsB]) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  constexpr int width = pow2_ceil(TermsA > TermsB ? TermsA : TermsB);
  Real c[2 * width];
  AOARASHI_UNROLL
  for(int i = 0; i < width; ++i) {
    c[i] = i < TermsA ? a[i] : Real(0);
    c[width + i] = i < TermsB ? b[i] : Real(0);
  }
  merge<0, (2 * width) - 1, 1>(c);
  Real d[TermsA + TermsB];
  AOARASHI_UNROLL
  for(int i = 0; i < TermsA + TermsB; ++i)
    d[i] = c[i];
  return renormalize<Terms>(d);
}

AOARASHI_HOST_DEVICE constexpr int mul_column(int terms, int terms_a, int terms_b) AOARASHI_AMP {
  int most = 1;
  int carried = 0;
  for(int k = 0; k < terms; ++k) {
    int m = carried;
    for(int i = 0; i <= k; ++i) {
      if(i < terms_a && k - 1 - i >= 0 && k - 1 - i < terms_b)
        ++m;
      if(i < terms_a && k - i < terms_b)
        ++m;
    }
    most = m > most ? m : most;
    carried = m > 0 ? m - 1 : 0;
  }
  return most;
}
// Sorted before renormalize: the magnitudes of the terms need not follow the orders.
template<int Terms, int TermsA, int TermsB, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> mul(const Real (&a)[TermsA], const Real (&b)[TermsB]) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  constexpr int cap = mul_column(Terms, TermsA, TermsB);
  constexpr int width = pow2_ceil(Terms + 1);
  Real z[width];
  Real lo[TermsA][TermsB];
  Real carry[cap];
  Real last = Real(0);
  int nc = 0;
  AOARASHI_UNROLL
  for(int k = 0; k < Terms; ++k) {
    Real col[cap];
    int m = 0;
    AOARASHI_UNROLL
    for(int i = 0; i < k; ++i)
      if(i < TermsA && k - 1 - i < TermsB)
        col[m++] = lo[i][k - 1 - i];
    AOARASHI_UNROLL
    for(int c = 0; c < cap; ++c)
      if(c < nc)
        col[m++] = carry[c];
    AOARASHI_UNROLL
    for(int i = 0; i <= k; ++i)
      if(i < TermsA && k - i < TermsB)
        col[m++] = k < Terms - 1 ? two_prod(a[i], b[k - i], &lo[i][k - i]) : mul_rn(a[i], b[k - i]);
    Real s = m > 0 ? col[0] : Real(0);
    nc = 0;
    AOARASHI_UNROLL
    for(int j = 1; j < cap; ++j)
      if(j < m) {
        Real e;
        s = two_sum(s, col[j], &e);
        if(k < Terms - 1)
          carry[nc++] = e;
        else
          last += e;
      }
    z[k] = s;
  }
  AOARASHI_UNROLL
  for(int i = 0; i <= Terms; ++i)
    if(i < TermsA && Terms - i < TermsB)
      last += mul_rn(a[i], b[Terms - i]);
  z[Terms] = last;
  AOARASHI_UNROLL
  for(int i = Terms + 1; i < width; ++i)
    z[i] = Real(0);
  sort<0, width - 1>(z);
  Real d[Terms + 1];
  AOARASHI_UNROLL
  for(int i = 0; i <= Terms; ++i)
    d[i] = z[i];
  return renormalize<Terms>(d);
}

template<typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<2, Real> pair(Real h, Real l) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  multi_float<2, Real> r;
  r.v[0] = fast_two_sum(h, l, &r.v[1]);
  return r;
}
// p dominates s and l. The last Fast2Sum is needed: h and e1 + e2 need not be strongly
// nonoverlapping where p + t is a tie that e2 tips.
template<typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<2, Real> pair3(Real p, Real s, Real l) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  Real e1;
  Real e2;
  const Real t = two_sum(s, l, &e2);
  const Real h = fast_two_sum(p, t, &e1);
  return pair(h, e1 + e2);
}
template<typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<2, Real> add2(const Real (&x)[2], const Real (&y)[2]) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  Real sl;
  Real tl;
  Real vl;
  const Real sh = two_sum(x[0], y[0], &sl);
  const Real th = two_sum(x[1], y[1], &tl);
  const Real vh = fast_two_sum(sh, sl + th, &vl);
  return pair(vh, tl + vl);
}
template<typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<2, Real> add2(const Real (&x)[2], Real y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  Real sl;
  const Real sh = two_sum(x[0], y, &sl);
  return pair(sh, x[1] + sl);
}
template<typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<2, Real> mul2(const Real (&x)[2], const Real (&y)[2]) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  Real cl;
  const Real ch = two_prod(x[0], y[0], &cl);
  return pair(ch, cl + (mul_rn(x[0], y[1]) + mul_rn(x[1], y[0])));
}
template<typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<2, Real> mul2(const Real (&x)[2], Real y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  Real cl;
  const Real ch = two_prod(x[0], y, &cl);
  return pair(ch, cl + mul_rn(x[1], y));
}
template<typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<2, Real> precise_mul2(const Real (&x)[2], const Real (&y)[2]) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  Real lo;
  Real e1;
  Real e2;
  const Real p = two_prod(x[0], y[0], &lo);
  const Real s = two_sum(two_sum(lo, mul_rn(x[0], y[1]), &e1), mul_rn(x[1], y[0]), &e2);
  return pair3(p, s, (e1 + e2) + mul_rn(x[1], y[1]));
}
// Not pair3(p, s, e1): the TwoSum of s and its error e1 is (s, e1).
template<typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<2, Real> precise_mul2(const Real (&x)[2], Real y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  Real lo;
  Real e1;
  Real eh;
  const Real p = two_prod(x[0], y, &lo);
  const Real s = two_sum(lo, mul_rn(x[1], y), &e1);
  const Real h = fast_two_sum(p, s, &eh);
  return pair(h, eh + e1);
}

#define AOARASHI_INCLUDING_MULTI_FLOAT_FPAN
#include "details/multi_float_fpan.inc"
#undef AOARASHI_INCLUDING_MULTI_FLOAT_FPAN

template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr Real sum(const Real (&x)[Terms]) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  Real s = x[Terms - 1];
  AOARASHI_UNROLL
  for(int i = Terms - 2; i >= 0; --i)
    s = x[i] + s;
  return s;
}
template<int Count, int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Count, Real> take(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  multi_float<Count, Real> r;
  AOARASHI_UNROLL
  for(int k = 0; k < Count; ++k)
    r.v[k] = k < Terms ? x.v[k] : Real(0);
  return r;
}
template<typename Source, typename Real>
concept wide_int = std::integral<Source> && sizeof(Source) == 4 && std::same_as<Real, float>;
template<typename Source, typename Real>
concept wider = wide_int<Source, Real> || (std::same_as<Source, double> && std::same_as<Real, float>);
template<typename Source>
// NOLINTNEXTLINE(google-runtime-float)
concept cpu_wider = (std::integral<Source> && sizeof(Source) == 8) || std::same_as<Source, long double>;
template<typename Real, typename Source>
AOARASHI_HOST_DEVICE constexpr Real high_part(Source x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  if constexpr(wide_int<Source, Real>)
    return static_cast<Real>(x & ~static_cast<Source>(0xff));
  else
    return static_cast<Real>(x);
}
template<typename Real, typename Source>
AOARASHI_HOST_DEVICE constexpr Real low_part(Source x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  if constexpr(wide_int<Source, Real>)
    return static_cast<Real>(x & static_cast<Source>(0xff));
  else
    return Real(0);
}
// The terms may overlap a little, unlike sum_of's.
template<int Terms, typename Real, typename... Values>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> exact_sum(Values... x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  constexpr int count = sizeof...(Values);
  constexpr int width = pow2_ceil(count);
  Real c[width] = {static_cast<Real>(x)...};
  sort<0, width - 1>(c);
  Real d[count];
  AOARASHI_UNROLL
  for(int i = 0; i < count; ++i)
    d[i] = c[i];
  return renormalize<Terms>(d);
}
template<int Passes, int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> passes(multi_float<Terms, Real> x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  AOARASHI_UNROLL
  for(int p = 0; p < Passes; ++p) {
    AOARASHI_UNROLL
    for(int i = 0; i + 1 < Terms; i += 2)
      x.v[i] = two_sum(x.v[i], x.v[i + 1], &x.v[i + 1]);
    AOARASHI_UNROLL
    for(int i = 1; i + 1 < Terms; i += 2)
      x.v[i] = two_sum(x.v[i], x.v[i + 1], &x.v[i + 1]);
  }
  return x;
}
// N passes for more than two terms: no bound is proven, and on exact_sum's results of tie-prone
// sums no more than N - 1 changed anything.
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> nonoverlapping(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return passes<(Terms <= 2 ? Terms - 1 : Terms)>(x);
}

// mul_any, for the quotients and functions, does not take the networks of products: they lose bits
// that the quotients and functions need.
template<int Terms, int TermsA, int TermsB, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> add_any(const Real (&a)[TermsA], const Real (&b)[TermsB]) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  if constexpr(Terms == 2 && TermsA == 2 && TermsB == 1)
    return add2(a, b[0]);
  else if constexpr(Terms == 2 && TermsA == 1 && TermsB == 2)
    return add2(b, a[0]);
  else if constexpr(Terms >= 2 && Terms <= 4 && TermsA <= Terms && TermsB <= Terms)
    return fpan<Terms, TermsA, TermsB>::add(a, b);
  else if constexpr(Terms >= 2 && Terms + 1 <= 4 && TermsA <= Terms + 1 && TermsB <= Terms + 1)
    return take<Terms>(fpan<Terms + 1, TermsA, TermsB>::add(a, b));
  else
    return add<Terms>(a, b);
}
template<int Terms, int TermsA, int TermsB, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> mul_any(const Real (&a)[TermsA], const Real (&b)[TermsB]) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  if constexpr(Terms == 2 && TermsA == 2 && TermsB == 2) {
    return precise_mul2(a, b);
  }
  else if constexpr(Terms == 2 && TermsA == 2 && TermsB == 1) {
    return precise_mul2(a, b[0]);
  }
  else if constexpr(Terms == 2 && TermsA == 1 && TermsB == 2) {
    return precise_mul2(b, a[0]);
  }
  else if constexpr(Terms == 2 && TermsA == 1 && TermsB == 1) {
    multi_float<2, Real> r;
    r.v[0] = two_prod(a[0], b[0], &r.v[1]);
    return r;
  }
  else {
    return mul<Terms>(a, b);
  }
}
// The passes that make mul's results strongly nonoverlapping: two for three terms and three for
// four (checked with FPANVerifier, and by hand for one pair of four terms); more terms take N, as
// no bound is proven.
AOARASHI_HOST_DEVICE constexpr int product_passes(int terms) AOARASHI_AMP {
  if(terms <= 2)
    return 0;
  return terms <= 4 ? terms - 1 : terms;
}
template<int Terms, int TermsB, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> precise_mul(const Real (&a)[Terms], const Real (&b)[TermsB]) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return passes<product_passes(Terms)>(mul_any<Terms>(a, b));
}
template<int Terms, int TermsB, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> net_mul(const Real (&a)[Terms], const Real (&b)[TermsB]) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  if constexpr(Terms == 2 && TermsB == 2)
    return mul2(a, b);
  else if constexpr(Terms == 2 && TermsB == 1)
    return mul2(a, b[0]);
  else if constexpr(Terms == 3 || Terms == 4)
    return fpan_mul<Terms, Terms, TermsB>::mul(a, b);
  else
    return precise_mul<Terms>(a, b);
}
template<typename Real, int TermsY>
AOARASHI_HOST_DEVICE constexpr multi_float<2, Real> div2(const multi_float<2, Real>& x, const Real (&y)[TermsY], Real inv) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  Real q[3];
  multi_float<2, Real> r = x;
  AOARASHI_UNROLL
  for(int k = 0; k < 3; ++k) {
    q[k] = mul_rn(r.v[0], inv);
    const Real m[1] = {-q[k]};
    if(k < 2)
      r = add_any<2>(r.v, mul_any<2>(y, m).v);
  }
  return pair3(q[0], q[1], q[2]);
}
template<typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<2, Real> sqrt2(const multi_float<2, Real>& x, Real s0, Real h) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  Real d[3] = {s0};
  multi_float<2, Real> r = x;
  AOARASHI_UNROLL
  for(int k = 0; k < 3; ++k) {
    if(k > 0)
      d[k] = mul_rn(r.v[0], h);
    const Real t[2] = {k > 0 ? mul_rn(Real(2), d[0]) : d[0], k > 0 ? d[k] : Real(0)};
    if(k < 2)
      r = add_any<2>(r.v, mul2(t, -d[k]).v); // precise_mul2 gains nothing here
  }
  return pair3(d[0], d[1], d[2]);
}
// 1 / y to about 2p bits, y given by its first two terms.
template<typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<2, Real> recip2(Real y0, Real y1) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const Real inv = Real(1) / y0;
  Real e;
  const Real p = two_prod(y0, inv, &e);
  return pair(inv, mul_rn(inv, ((Real(1) - p) - e) - mul_rn(y1, inv)));
}
// Each correction of a first result of about 2p bits gains about 2p bits.
AOARASHI_HOST_DEVICE constexpr int corrections(int terms) AOARASHI_AMP {
  return terms <= 3 ? 1 : terms / 2;
}
// The leading term of r - y c, c a first correction for the residual r: y0 c0 is within a factor 1
// +- 2^-22 of r[0], so that r[0] - y0 c0 is exact.
template<int TermsY, typename Real>
AOARASHI_HOST_DEVICE constexpr Real residual(const Real (&r)[4], const Real (&y)[TermsY], const Real (&c)[2]) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  Real e00;
  Real e01;
  Real e10 = Real(0);
  Real a1;
  Real a2;
  Real a3;
  Real a4;
  const Real p00 = two_prod(y[0], c[0], &e00);
  const Real p01 = two_prod(y[0], c[1], &e01);
  Real p10 = Real(0);
  Real lo = Real(0);
  if constexpr(TermsY > 1) {
    p10 = two_prod(y[1], c[0], &e10);
    lo = mul_rn(y[1], c[1]);
    if constexpr(TermsY > 2)
      lo = lo + mul_rn(y[2], c[0]);
  }
  Real s = two_sum(r[0] - p00, r[1], &a1);
  s = two_sum(s, -p01, &a2);
  s = two_sum(s, -p10, &a3);
  s = two_sum(s, -e00, &a4);
  return s + ((((r[2] - e01) - e10) - lo) + ((a1 + a2) + (a3 + a4)));
}

template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> overflowed(const multi_float<Terms, Real>& x, bool neg) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const bool over = ! (x.v[0] - x.v[0] == Real(0));
  const Real infinity = static_cast<Real>(neg ? -inf<float>() : inf<float>());
  multi_float<Terms, Real> r;
  AOARASHI_UNROLL
  for(int i = 0; i < Terms; ++i) {
    const Real limit = i == 0 ? infinity : Real(0);
    r.v[i] = over ? limit : x.v[i];
  }
  return r;
}
}  // namespace details

template<int Terms, typename Real>
struct multi_float {
  static_assert(Terms >= 1, "multi_float needs at least one term");
  static_assert(std::is_same_v<Real, float> || std::is_same_v<Real, double>, "multi_float holds float or double");

  // NOLINTNEXTLINE(misc-non-private-member-variables-in-classes)
  Real v[Terms]; // largest first

  // The terms zeroed by v{Real(0)} for MSVC, whose constant evaluation cannot bit-cast the elements
  // that v{} zeroes; by v{} for the others, as v{Real(0)} changes nanoha's shader code. So in the
  // constructors below.
#if defined(_MSC_VER) && ! defined(__clang__)
  AOARASHI_HOST_DEVICE constexpr multi_float() AOARASHI_AMP : v{Real(0)} {}
#else
  AOARASHI_HOST_DEVICE constexpr multi_float() AOARASHI_AMP : v{} {}
#endif
  // NOLINTBEGIN(*-explicit-constructor): the operands of the operators may be numbers.
  AOARASHI_HOST_DEVICE constexpr multi_float(Real x) AOARASHI_AMP : v{x} {}
  template<std::same_as<double> Source>
  requires std::same_as<Real, float>
  AOARASHI_HOST_DEVICE constexpr multi_float(Source x) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    const auto a = static_cast<float>(x);
    // NOLINTNEXTLINE(misc-redundant-expression): false for infinities and NaNs.
    if(! (a - a == 0.0f)) {
      *this = multi_float(a);
      return;
    }
    const double r = x - details::widen(a);
    const auto b = static_cast<float>(r);
    *this = details::overflowed(sum_of(a, b, static_cast<float>(r - details::widen(b))), x < 0.0);
  }
  template<details::wide_int<Real> Source>
  AOARASHI_HOST_DEVICE constexpr multi_float(Source x) AOARASHI_AMP
#if defined(_MSC_VER) && ! defined(__clang__)
      :
      v{Real(0)}
#else
      :
      v{}
#endif
  {
    AOARASHI_PREAMBLE
    const float h = details::high_part<Real>(x);
    const float l = details::low_part<Real>(x);
    if constexpr(Terms == 1)
      v[0] = h + l;
    else
      v[0] = fast_two_sum(h, l, &v[1]);
  }
  template<std::integral Source>
  requires (sizeof(Source) == 8)
  AOARASHI_HOST constexpr multi_float(Source x) AOARASHI_CPU
#if defined(_MSC_VER) && ! defined(__clang__)
      :
      v{Real(0)}
#else
      :
      v{}
#endif
  {
    AOARASHI_PREAMBLE
    if constexpr(Terms == 1)
      v[0] = static_cast<Real>(x);
    else if constexpr(std::is_same_v<Real, float>)
      *this = sum_of(
          static_cast<float>(x & ~static_cast<Source>(0xffffffffff)),
          details::mul_rn(static_cast<float>(x >> 16u & static_cast<Source>(0xffffff)), 0x1p16f),
          static_cast<float>(x & static_cast<Source>(0xffff)));
    else
      *this = sum_of(static_cast<double>(x & ~static_cast<Source>(0x7ff)), static_cast<double>(x & static_cast<Source>(0x7ff)));
  }
  // Holds x exactly where a long double has up to 106 bits.
  // NOLINTNEXTLINE(google-runtime-float)
  template<std::same_as<long double> Source>
  AOARASHI_HOST constexpr multi_float(Source x) AOARASHI_CPU
#if defined(_MSC_VER) && ! defined(__clang__)
      :
      v{Real(0)}
#else
      :
      v{}
#endif
  {
    AOARASHI_PREAMBLE
    const auto h = static_cast<double>(x);
    const auto l = static_cast<double>(x - static_cast<Source>(h));
    // NOLINTNEXTLINE(misc-redundant-expression): false for infinities and NaNs.
    if(! (h - h == 0.0)) {
      v[0] = static_cast<Real>(h);
      return;
    }
    if constexpr(Terms == 1) {
      v[0] = static_cast<Real>(x);
    }
    else if constexpr(std::is_same_v<Real, float>) {
      const multi_float<3, float> a(h);
      const multi_float<3, float> b(l);
      *this = details::overflowed(sum_of(a.v[0], a.v[1], a.v[2], b.v[0], b.v[1], b.v[2]), x < 0);
    }
    else {
      *this = details::overflowed(sum_of(h, l), x < 0);
    }
  }
  // NOLINTEND(*-explicit-constructor)

  template<typename... Values>
  AOARASHI_HOST_DEVICE static constexpr multi_float sum_of(Values... x) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    static_assert(
        ((! std::is_floating_point_v<Values> || sizeof(Values) <= sizeof(Real)) && ...),
        "sum_of: a double is no float term; pass floats (or construct the multi_float from it)");
    static_assert(((! std::is_integral_v<Values> || sizeof(Values) <= 4) && ...), "sum_of: integers of 32 bits at most (construct the multi_float from a wider one)");
    if constexpr((details::wide_int<Values, Real> || ...))
      return details::nonoverlapping(details::exact_sum<Terms, Real>(details::high_part<Real>(x)..., details::low_part<Real>(x)...));
    else
      return details::nonoverlapping(details::exact_sum<Terms, Real>(x...));
  }

  AOARASHI_HOST_DEVICE [[nodiscard]] constexpr Real hi() const AOARASHI_AMP { AOARASHI_PREAMBLE return v[0]; }
  // The first term where it is an infinity or a NaN: an infinity of the other sign among the others
  // would turn the sum into a NaN.
  AOARASHI_HOST_DEVICE [[nodiscard]] constexpr Real value() const AOARASHI_AMP {
    AOARASHI_PREAMBLE
    const Real s = details::sum(v);
    return v[0] - v[0] == Real(0) ? s : v[0];
  }

  template<typename Target>
  requires std::same_as<Target, float> || std::same_as<Target, double>
  AOARASHI_HOST_DEVICE constexpr explicit operator Target() const AOARASHI_AMP {
    AOARASHI_PREAMBLE
    if constexpr(sizeof(Target) > sizeof(Real)) {
      Target w[Terms];
      AOARASHI_UNROLL
      for(int k = 0; k < Terms; ++k)
        w[k] = details::widen(v[k]);
      const Target s = details::sum(w);
      return v[0] - v[0] == Real(0) ? s : static_cast<Target>(v[0]);
    }
    else {
      return static_cast<Target>(value());
    }
  }
  // NOLINTNEXTLINE(google-runtime-float)
  template<std::same_as<long double> Target>
  AOARASHI_HOST constexpr explicit operator Target() const AOARASHI_CPU {
    AOARASHI_PREAMBLE
    Target s = v[Terms - 1];
    for(int k = Terms - 2; k >= 0; --k)
      s = v[k] + s;
    return v[0] - v[0] == Real(0) ? s : static_cast<Target>(v[0]);
  }

  AOARASHI_HOST_DEVICE constexpr multi_float& operator+=(const multi_float& y) AOARASHI_AMP { AOARASHI_PREAMBLE return * this = *this + y; }
  AOARASHI_HOST_DEVICE constexpr multi_float& operator-=(const multi_float& y) AOARASHI_AMP { AOARASHI_PREAMBLE return * this = *this - y; }
  AOARASHI_HOST_DEVICE constexpr multi_float& operator*=(const multi_float& y) AOARASHI_AMP { AOARASHI_PREAMBLE return * this = *this * y; }
  AOARASHI_HOST_DEVICE constexpr multi_float& operator/=(const multi_float& y) AOARASHI_AMP { AOARASHI_PREAMBLE return * this = *this / y; }
  AOARASHI_HOST_DEVICE constexpr multi_float& operator+=(Real y) AOARASHI_AMP { AOARASHI_PREAMBLE return * this = *this + y; }
  AOARASHI_HOST_DEVICE constexpr multi_float& operator-=(Real y) AOARASHI_AMP { AOARASHI_PREAMBLE return * this = *this - y; }
  AOARASHI_HOST_DEVICE constexpr multi_float& operator*=(Real y) AOARASHI_AMP { AOARASHI_PREAMBLE return * this = *this * y; }
  AOARASHI_HOST_DEVICE constexpr multi_float& operator/=(Real y) AOARASHI_AMP { AOARASHI_PREAMBLE return * this = *this / y; }
  // The wider types in N terms, as x = x + multi_float(y): the conversion to T, which rounds, would
  // come before the one to multi_float.
// NOLINTBEGIN(bugprone-macro-parentheses): OP is an operator.
#define AOARASHI_ASSIGN(OP) \
  template<details::wider<Real> Source> \
  requires (Terms > 1) \
  AOARASHI_HOST_DEVICE constexpr multi_float& operator OP## = (Source y)AOARASHI_AMP { \
    AOARASHI_PREAMBLE return * this = *this OP multi_float(y); \
  } \
  template<details::cpu_wider Source> \
  requires (Terms > 1) \
  AOARASHI_HOST constexpr multi_float& operator OP## = (Source y)AOARASHI_CPU { \
    AOARASHI_PREAMBLE return * this = *this OP multi_float(y); \
  }
  AOARASHI_ASSIGN(+)
  AOARASHI_ASSIGN(-)
  AOARASHI_ASSIGN(*)
  AOARASHI_ASSIGN(/)
#undef AOARASHI_ASSIGN
  // NOLINTEND(bugprone-macro-parentheses)
#if defined(__clang__) && (defined(__CUDA__) || defined(__HIP__))
  // The host-only conversions above, deleted in device code: clang drops a host function from the
  // candidates there and would take multi_float(T) or operator OP=(T), rounding y to T first.
  template<details::cpu_wider Source>
  __attribute__((device)) multi_float(Source x) = delete;
  template<details::cpu_wider Source>
  requires (Terms > 1)
  __attribute__((device)) multi_float& operator+=(Source y) = delete;
  template<details::cpu_wider Source>
  requires (Terms > 1)
  __attribute__((device)) multi_float& operator-=(Source y) = delete;
  template<details::cpu_wider Source>
  requires (Terms > 1)
  __attribute__((device)) multi_float& operator*=(Source y) = delete;
  template<details::cpu_wider Source>
  requires (Terms > 1)
  __attribute__((device)) multi_float& operator/=(Source y) = delete;
#endif
};

using double_float = multi_float<2, float>;
using triple_float = multi_float<3, float>;
using quad_float = multi_float<4, float>;
using double_double = multi_float<2, double>;

template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> operator-(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  multi_float<Terms, Real> r;
  AOARASHI_UNROLL
  for(int i = 0; i < Terms; ++i)
    r.v[i] = -x.v[i];
  return r;
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> operator+(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return x;
}

template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> operator+(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return details::add_any<Terms>(x.v, y.v);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> operator+(const multi_float<Terms, Real>& x, Real y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const Real b[1] = {y};
  return details::add_any<Terms>(x.v, b);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> operator+(Real x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return y + x;
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> operator-(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return x + -y;
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> operator-(const multi_float<Terms, Real>& x, Real y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return x + -y;
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> operator-(Real x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return -y + x;
}

template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> operator*(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  if constexpr(Terms == 1)
    return details::mul_any<Terms>(x.v, y.v);
  else
    return details::net_mul<Terms>(x.v, y.v);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> operator*(const multi_float<Terms, Real>& x, Real y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const Real b[1] = {y};
  if constexpr(Terms == 1)
    return details::mul_any<Terms>(x.v, b);
  else
    return details::net_mul<Terms>(x.v, b);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> operator*(Real x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return y * x;
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> precise_multiply(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return details::precise_mul<Terms>(x.v, y.v);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> precise_multiply(const multi_float<Terms, Real>& x, Real y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const Real b[1] = {y};
  return details::precise_mul<Terms>(x.v, b);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> precise_multiply(Real x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return precise_multiply(y, x);
}

template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> mul_pow2(const multi_float<Terms, Real>& x, Real p) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  multi_float<Terms, Real> r;
  AOARASHI_UNROLL
  for(int i = 0; i < Terms; ++i)
    r.v[i] = details::mul_rn(x.v[i], p);
  return r;
}

namespace details {
// The exponent that x / y scales y0 to (-1) and sqrt its root to (0): near 1, or higher where N
// terms there would fall below the normal range (float from six terms).
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr int scaled_exponent(int lowest) AOARASHI_AMP {
  const int e = std::is_same_v<Real, float> ? (24 * Terms) - 125 : (53 * Terms) - 1021;
  return e > lowest ? e : lowest;
}
// Scaled, because terms of 1 / y could flush (or underflow): x s / y s runs near the scale of the
// quotient, and x s overflows only with the quotient. From six float terms, y0 s is higher, and s
// at most takes x0 s to 2^126 (or is 1: it does not scale y's low terms down).
template<int Terms>
AOARASHI_HOST_DEVICE constexpr float quotient_scale(float x0, float y0) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  constexpr int scaled = scaled_exponent<Terms, float>(-1);
  int f = 254 + scaled - static_cast<int>(__builtin_bit_cast(unsigned, y0) >> 23u & 0xffu);
  if constexpr(scaled > -1) {
    const int g = 380 - static_cast<int>(__builtin_bit_cast(unsigned, x0) >> 23u & 0xffu);
    const int c = g > 127 ? g : 127;
    f = f < c ? f : c;
    f = f > 254 ? 254 : f;
  }
  // A quotient in the lowest binade of normal numbers: x s would be below it (and flush on the
  // accelerator); y s twice as large keeps it in.
  if(static_cast<int>(__builtin_bit_cast(unsigned, x0) >> 23u & 0xffu) + f - 127 < 1 && f < 254)
    ++f;
  return __builtin_bit_cast(float, static_cast<unsigned>(f < 1 ? 1 : f) << 23u);
}
template<int Terms>
AOARASHI_HOST_DEVICE constexpr double quotient_scale(double x0, double y0) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  constexpr int scaled = scaled_exponent<Terms, double>(-1);
  int f = 2046 + scaled - static_cast<int>(double_hi(y0) >> 20u & 0x7ffu);
  if constexpr(scaled > -1) {
    const int g = 3068 - static_cast<int>(double_hi(x0) >> 20u & 0x7ffu);
    const int c = g > 1023 ? g : 1023;
    f = f < c ? f : c;
    f = f > 2046 ? 2046 : f;
  }
  if(static_cast<int>(double_hi(x0) >> 20u & 0x7ffu) + f - 1023 < 1 && f < 2046)
    ++f;
  return make_double(0u, static_cast<unsigned>(f < 1 ? 1 : f) << 20u);
}
}  // namespace details

// Four terms take the last correction from the leading term of the residual alone, which needs no
// more bits, not from another full correction.
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> operator/(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  if constexpr(Terms == 1) {
    return multi_float<Terms, Real>(x.v[0] / y.v[0]);
  }
  else {
    const Real s = details::quotient_scale<Terms>(x.v[0], y.v[0]);
    const multi_float<Terms, Real> xs = mul_pow2(x, s);
    const multi_float<Terms, Real> ys = mul_pow2(y, s);
    if constexpr(Terms == 2) {
      return details::div2(xs, ys.v, Real(1) / ys.v[0]);
    }
    else {
      const multi_float<2, Real> recip = details::recip2(ys.v[0], ys.v[1]);
      const multi_float<2, Real> q2 = details::mul2(details::take<2>(xs).v, recip.v);
      const multi_float<Terms, Real> r = xs - details::mul_any<Terms>(ys.v, q2.v);
      const multi_float<2, Real> c1 = details::mul2(details::take<2>(r).v, recip.v);
      multi_float<Terms, Real> q = details::add_any<Terms>(q2.v, c1.v);
      if constexpr(Terms == 4) {
        const Real c[1] = {details::mul_rn(details::residual(r.v, details::take<3>(ys).v, c1.v), recip.v[0])};
        q = details::add_any<Terms>(q.v, c);
      }
      else {
        AOARASHI_UNROLL
        for(int i = 1; i < details::corrections(Terms); ++i)
          q = q + details::take<Terms>(details::mul2(details::take<2>(xs - details::mul_any<Terms>(ys.v, q.v)).v, recip.v));
      }
      return q;
    }
  }
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> operator/(const multi_float<Terms, Real>& x, Real y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  if constexpr(Terms == 1) {
    return multi_float<Terms, Real>(x.v[0] / y);
  }
  else {
    const Real s = details::quotient_scale<Terms>(x.v[0], y);
    const multi_float<Terms, Real> xs = mul_pow2(x, s);
    const Real b[1] = {details::mul_rn(y, s)};
    if constexpr(Terms == 2) {
      return details::div2(xs, b, Real(1) / b[0]);
    }
    else {
      const multi_float<2, Real> recip = details::recip2(b[0], Real(0));
      const multi_float<2, Real> q2 = details::mul2(details::take<2>(xs).v, recip.v);
      const multi_float<Terms, Real> r = xs - details::mul_any<Terms>(q2.v, b);
      const multi_float<2, Real> c1 = details::mul2(details::take<2>(r).v, recip.v);
      multi_float<Terms, Real> q = details::add_any<Terms>(q2.v, c1.v);
      if constexpr(Terms == 4) {
        const Real c[1] = {details::mul_rn(details::residual(r.v, b, c1.v), recip.v[0])};
        q = details::add_any<Terms>(q.v, c);
      }
      else {
        AOARASHI_UNROLL
        for(int i = 1; i < details::corrections(Terms); ++i)
          q = q + details::take<Terms>(details::mul2(details::take<2>(xs - details::mul_any<Terms>(q.v, b)).v, recip.v));
      }
      return q;
    }
  }
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> operator/(Real x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return multi_float<Terms, Real>(x) / y;
}

namespace details {
// Where the difference overflows (to an infinity or NaN), the difference of the leading terms
// decides: they then differ by more than all the other terms (or are infinities of one sign,
// equal). From five terms on, the sorted sum (add) of two values with the same leading term may
// overflow before that term cancels: there, the other terms are subtracted alone.
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr Real sign_of_difference(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  Real d;
  if constexpr(Terms > 4) {
    const bool same = (x.v[0] == y.v[0]) & (x.v[0] - x.v[0] == Real(0));
    multi_float<Terms, Real> a;
    multi_float<Terms, Real> b;
    AOARASHI_UNROLL
    for(int i = 0; i < Terms; ++i) {
      const int next = i + 1 < Terms ? i + 1 : i;
      const Real x_next = i + 1 < Terms ? x.v[next] : Real(0);
      const Real y_next = i + 1 < Terms ? y.v[next] : Real(0);
      a.v[i] = same ? x_next : x.v[i];
      b.v[i] = same ? y_next : y.v[i];
    }
    d = (a - b).v[0];
  }
  else {
    d = (x - y).v[0];
  }
  // NOLINTNEXTLINE(readability-avoid-nested-conditional-operator): other forms change the shader code.
  return d - d == Real(0) ? d : x.v[0] == y.v[0] ? Real(0) : x.v[0] - y.v[0];
}
}  // namespace details
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr bool operator<(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return details::sign_of_difference(x, y) < Real(0);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr bool operator>(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return details::sign_of_difference(x, y) > Real(0);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr bool operator<=(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return details::sign_of_difference(x, y) <= Real(0);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr bool operator>=(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return details::sign_of_difference(x, y) >= Real(0);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr bool operator==(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return details::sign_of_difference(x, y) == Real(0);
}
template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr bool operator!=(const multi_float<Terms, Real>& x, const multi_float<Terms, Real>& y) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  return details::sign_of_difference(x, y) != Real(0);
}

template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> fabs(const multi_float<Terms, Real>& x) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const bool neg = x.v[0] < Real(0);
  multi_float<Terms, Real> r;
  AOARASHI_UNROLL
  for(int i = 0; i < Terms; ++i)
    r.v[i] = neg ? -x.v[i] : x.v[i];
  return r;
}
namespace details {
// For x0 > 0: *in = 4^k and *out = 2^-k with x0 4^k in [4^high, 4^(high + 1)). 62 and 510: the
// largest for which the square of the scaled root stays finite. k is clamped to the normal powers,
// which leaves x0 4^k lower for a subnormal x0.
template<int Terms>
AOARASHI_HOST_DEVICE constexpr void root_scale(float x0, float* in, float* out) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  constexpr int high = scaled_exponent<Terms, float>(0) < 62 ? scaled_exponent<Terms, float>(0) : 62;
  // NOLINTNEXTLINE(bugprone-signed-bitwise): rounds down.
  int k = high - ((static_cast<int>(__builtin_bit_cast(unsigned, x0) >> 23u & 0xffu) - 127) >> 1u);
  k = k < 63 ? k : 63;
  *in = __builtin_bit_cast(float, static_cast<unsigned>(127 + (2 * k)) << 23u);
  *out = __builtin_bit_cast(float, static_cast<unsigned>(127 - k) << 23u);
}
template<int Terms>
AOARASHI_HOST_DEVICE constexpr void root_scale(double x0, double* in, double* out) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  constexpr int high = scaled_exponent<Terms, double>(0) < 510 ? scaled_exponent<Terms, double>(0) : 510;
  // NOLINTNEXTLINE(bugprone-signed-bitwise): rounds down.
  int k = high - ((static_cast<int>(double_hi(x0) >> 20u & 0x7ffu) - 1023) >> 1u);
  k = k < 511 ? k : 511;
  *in = make_double(0u, static_cast<unsigned>(1023 + (2 * k)) << 20u);
  *out = make_double(0u, static_cast<unsigned>(1023 - k) << 20u);
}
}  // namespace details

template<int Terms, typename Real>
AOARASHI_HOST_DEVICE constexpr multi_float<Terms, Real> sqrt(const multi_float<Terms, Real>& xu) AOARASHI_AMP {
  AOARASHI_PREAMBLE
  const bool pos = (xu.v[0] > Real(0)) & (xu.v[0] < details::inf<Real>());
  Real in = Real(1);
  Real out = Real(1);
  if constexpr(Terms > 1)
    details::root_scale<Terms>(pos ? xu.v[0] : Real(1), &in, &out);
  const multi_float<Terms, Real> x = mul_pow2(xu, in);
  // An accelerator that reads subnormal numbers as zeros scales one to zero: the root of 0 then.
  const bool scaled = pos & (x.v[0] > Real(0));
  const Real x0 = scaled ? x.v[0] : Real(1);
  const Real s0 = details::sqrt0(x0);
  const Real h = Real(0.5) / s0;
  multi_float<Terms, Real> s;
  if constexpr(Terms == 1) {
    s.v[0] = s0;
  }
  else if constexpr(Terms == 2) {
    s = details::sqrt2(x, s0, h);
  }
  else {
    Real e;
    Real f;
    const Real p = two_prod(s0, s0, &e);
    const multi_float<2, Real> s1 = details::pair(s0, details::mul_rn(((x0 - p) - e) + (scaled ? x.v[1] : Real(0)), h));
    const Real q = two_prod(s1.v[0], h, &f);
    const Real h_twice = details::mul_rn(Real(2), h);
    const multi_float<2, Real> h2 = details::pair(h, details::mul_rn(h_twice, ((Real(0.5) - q) - f) - details::mul_rn(s1.v[1], h)));
    const multi_float<Terms, Real> r = x - details::mul_any<Terms>(s1.v, s1.v);
    const multi_float<2, Real> c1 = details::mul2(details::take<2>(r).v, h2.v);
    s = details::add_any<Terms>(s1.v, c1.v);
    if constexpr(Terms == 4) {
      const Real y[3] = {details::mul_rn(Real(2), s1.v[0]), details::mul_rn(Real(2), s1.v[1]), c1.v[0]};
      const Real c[1] = {details::mul_rn(details::residual(r.v, y, c1.v), h)};
      s = details::add_any<Terms>(s.v, c);
    }
    else {
      AOARASHI_UNROLL
      for(int i = 1; i < details::corrections(Terms); ++i)
        s = s + details::take<Terms>(details::mul2(details::take<2>(x - details::mul_any<Terms>(s.v, s.v)).v, h2.v));
    }
  }
  // Term by term: a conditional of the whole would branch around the steps.
  const Real z = xu.v[0] < Real(0) ? details::nan<Real>() : xu.v[0];
  AOARASHI_UNROLL
  for(int i = 0; i < Terms; ++i) {
    const Real unscaled = i == 0 ? z : Real(0);
    s.v[i] = scaled ? details::mul_rn(s.v[i], out) : unscaled;
  }
  return s;
}

namespace low_level {
using details::add_exp;
using details::exact_sum;
using details::sum;
}  // namespace low_level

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

#endif  // AOARASHI_MULTI_FLOAT_H
