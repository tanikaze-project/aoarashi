// The sum and product of floating-point expansions by floating-point accumulation networks
// (D. K. Zhang and A. Aiken, High-Performance Branch-Free Algorithms for Extended-Precision
// Floating-Point Arithmetic, SC '25), as MultiFloats.jl writes them (src/mfadd.jl and
// src/mfmul.jl, commit 39cebe5fa0640ab59aa076fdb0b9e7a0e0bdeca7), under the MIT license:
//
//   Copyright (c) 2019-2026 David K. Zhang
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
//   associated documentation files (the "Software"), to deal in the Software without restriction,
//   including without limitation the rights to use, copy, modify, merge, publish, distribute,
//   sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all copies or
//   substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
//   NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
//   NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES
//   OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
//   CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// The operands must be strongly nonoverlapping (x[k-1] + x[k] rounds to x[k-1]), as the results
// are. multi_float.h includes this in namespace aoarashi::details.
#ifndef AOARASHI_INCLUDING_MULTI_FLOAT_FPAN
#error "include <aoarashi/multi_float.h> instead of this file"
#endif

template<int Terms, int TermsA, int TermsB>
struct fpan;

template<>
struct fpan<2, 1, 1> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<2, Real> add(const Real (&x)[1], const Real (&y)[1]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = fast_two_sum(t1, t2, &t4);
    multi_float<2, Real> r;
    r.v[0] = t3;
    r.v[1] = t4;
    return r;
  }
};

template<>
struct fpan<2, 1, 2> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<2, Real> add(const Real (&x)[1], const Real (&y)[2]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = fast_two_sum(t1, y[1], &t4);
    const Real t5 = t2 + t4;
    Real t7;
    const Real t6 = fast_two_sum(t3, t5, &t7);
    multi_float<2, Real> r;
    r.v[0] = t6;
    r.v[1] = t7;
    return r;
  }
};

template<>
struct fpan<2, 2, 1> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<2, Real> add(const Real (&x)[2], const Real (&y)[1]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = fast_two_sum(t1, x[1], &t4);
    const Real t5 = t2 + t4;
    Real t7;
    const Real t6 = fast_two_sum(t3, t5, &t7);
    multi_float<2, Real> r;
    r.v[0] = t6;
    r.v[1] = t7;
    return r;
  }
};

template<>
struct fpan<2, 2, 2> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<2, Real> add(const Real (&x)[2], const Real (&y)[2]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = two_sum(x[1], y[1], &t4);
    Real t6;
    const Real t5 = fast_two_sum(t1, t3, &t6);
    const Real t7 = t2 + t4;
    const Real t8 = t7 + t6;
    Real t10;
    const Real t9 = fast_two_sum(t5, t8, &t10);
    multi_float<2, Real> r;
    r.v[0] = t9;
    r.v[1] = t10;
    return r;
  }
};

template<>
struct fpan<3, 1, 1> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<3, Real> add(const Real (&x)[1], const Real (&y)[1]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = fast_two_sum(t1, t2, &t4);
    Real t6;
    const Real t5 = fast_two_sum(t3, t4, &t6);
    multi_float<3, Real> r;
    r.v[0] = t5;
    r.v[1] = t6;
    r.v[2] = Real(0);
    return r;
  }
};

template<>
struct fpan<3, 1, 2> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<3, Real> add(const Real (&x)[1], const Real (&y)[2]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = fast_two_sum(t1, y[1], &t4);
    Real t6;
    const Real t5 = two_sum(t2, t4, &t6);
    Real t8;
    const Real t7 = two_sum(t5, t6, &t8);
    Real t10;
    const Real t9 = fast_two_sum(t3, t7, &t10);
    Real t12;
    const Real t11 = fast_two_sum(t10, t8, &t12);
    Real t14;
    const Real t13 = fast_two_sum(t9, t11, &t14);
    Real t16;
    const Real t15 = fast_two_sum(t14, t12, &t16);
    multi_float<3, Real> r;
    r.v[0] = t13;
    r.v[1] = t15;
    r.v[2] = t16;
    return r;
  }
};

template<>
struct fpan<3, 1, 3> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<3, Real> add(const Real (&x)[1], const Real (&y)[3]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = fast_two_sum(t1, y[1], &t4);
    Real t6;
    const Real t5 = fast_two_sum(t3, y[2], &t6);
    Real t8;
    const Real t7 = two_sum(t2, t4, &t8);
    Real t10;
    const Real t9 = two_sum(t8, t6, &t10);
    Real t12;
    const Real t11 = two_sum(t7, t9, &t12);
    Real t14;
    const Real t13 = fast_two_sum(t5, t11, &t14);
    const Real t15 = t12 + t10;
    Real t17;
    const Real t16 = fast_two_sum(t14, t15, &t17);
    Real t19;
    const Real t18 = fast_two_sum(t13, t16, &t19);
    Real t21;
    const Real t20 = fast_two_sum(t19, t17, &t21);
    multi_float<3, Real> r;
    r.v[0] = t18;
    r.v[1] = t20;
    r.v[2] = t21;
    return r;
  }
};

template<>
struct fpan<3, 2, 1> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<3, Real> add(const Real (&x)[2], const Real (&y)[1]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = fast_two_sum(t1, x[1], &t4);
    Real t6;
    const Real t5 = two_sum(t2, t4, &t6);
    Real t8;
    const Real t7 = two_sum(t5, t6, &t8);
    Real t10;
    const Real t9 = fast_two_sum(t3, t7, &t10);
    Real t12;
    const Real t11 = fast_two_sum(t10, t8, &t12);
    Real t14;
    const Real t13 = fast_two_sum(t9, t11, &t14);
    Real t16;
    const Real t15 = fast_two_sum(t14, t12, &t16);
    multi_float<3, Real> r;
    r.v[0] = t13;
    r.v[1] = t15;
    r.v[2] = t16;
    return r;
  }
};

template<>
struct fpan<3, 2, 2> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<3, Real> add(const Real (&x)[2], const Real (&y)[2]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = two_sum(x[1], y[1], &t4);
    Real t6;
    const Real t5 = fast_two_sum(t1, t3, &t6);
    Real t8;
    const Real t7 = fast_two_sum(t5, t4, &t8);
    Real t10;
    const Real t9 = two_sum(t2, t6, &t10);
    Real t12;
    const Real t11 = two_sum(t10, t8, &t12);
    Real t14;
    const Real t13 = two_sum(t9, t11, &t14);
    Real t16;
    const Real t15 = fast_two_sum(t7, t13, &t16);
    const Real t17 = t14 + t12;
    Real t19;
    const Real t18 = fast_two_sum(t16, t17, &t19);
    Real t21;
    const Real t20 = fast_two_sum(t15, t18, &t21);
    Real t23;
    const Real t22 = fast_two_sum(t21, t19, &t23);
    multi_float<3, Real> r;
    r.v[0] = t20;
    r.v[1] = t22;
    r.v[2] = t23;
    return r;
  }
};

template<>
struct fpan<3, 2, 3> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<3, Real> add(const Real (&x)[2], const Real (&y)[3]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = two_sum(x[1], y[1], &t4);
    Real t6;
    const Real t5 = fast_two_sum(t1, t3, &t6);
    Real t8;
    const Real t7 = two_sum(t4, y[2], &t8);
    Real t10;
    const Real t9 = fast_two_sum(t5, t7, &t10);
    Real t12;
    const Real t11 = two_sum(t2, t6, &t12);
    const Real t13 = t12 + t8;
    Real t15;
    const Real t14 = two_sum(t13, t10, &t15);
    Real t17;
    const Real t16 = two_sum(t11, t14, &t17);
    Real t19;
    const Real t18 = fast_two_sum(t9, t16, &t19);
    const Real t20 = t17 + t15;
    Real t22;
    const Real t21 = fast_two_sum(t19, t20, &t22);
    Real t24;
    const Real t23 = fast_two_sum(t18, t21, &t24);
    Real t26;
    const Real t25 = fast_two_sum(t24, t22, &t26);
    multi_float<3, Real> r;
    r.v[0] = t23;
    r.v[1] = t25;
    r.v[2] = t26;
    return r;
  }
};

template<>
struct fpan<3, 3, 1> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<3, Real> add(const Real (&x)[3], const Real (&y)[1]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = fast_two_sum(t1, x[1], &t4);
    Real t6;
    const Real t5 = fast_two_sum(t3, x[2], &t6);
    Real t8;
    const Real t7 = two_sum(t2, t4, &t8);
    Real t10;
    const Real t9 = two_sum(t8, t6, &t10);
    Real t12;
    const Real t11 = two_sum(t7, t9, &t12);
    Real t14;
    const Real t13 = fast_two_sum(t5, t11, &t14);
    const Real t15 = t12 + t10;
    Real t17;
    const Real t16 = fast_two_sum(t14, t15, &t17);
    Real t19;
    const Real t18 = fast_two_sum(t13, t16, &t19);
    Real t21;
    const Real t20 = fast_two_sum(t19, t17, &t21);
    multi_float<3, Real> r;
    r.v[0] = t18;
    r.v[1] = t20;
    r.v[2] = t21;
    return r;
  }
};

template<>
struct fpan<3, 3, 2> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<3, Real> add(const Real (&x)[3], const Real (&y)[2]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = two_sum(x[1], y[1], &t4);
    Real t6;
    const Real t5 = fast_two_sum(t1, t3, &t6);
    Real t8;
    const Real t7 = two_sum(t4, x[2], &t8);
    Real t10;
    const Real t9 = fast_two_sum(t5, t7, &t10);
    Real t12;
    const Real t11 = two_sum(t2, t6, &t12);
    const Real t13 = t12 + t8;
    Real t15;
    const Real t14 = two_sum(t13, t10, &t15);
    Real t17;
    const Real t16 = two_sum(t11, t14, &t17);
    Real t19;
    const Real t18 = fast_two_sum(t9, t16, &t19);
    const Real t20 = t17 + t15;
    Real t22;
    const Real t21 = fast_two_sum(t19, t20, &t22);
    Real t24;
    const Real t23 = fast_two_sum(t18, t21, &t24);
    Real t26;
    const Real t25 = fast_two_sum(t24, t22, &t26);
    multi_float<3, Real> r;
    r.v[0] = t23;
    r.v[1] = t25;
    r.v[2] = t26;
    return r;
  }
};

template<>
struct fpan<3, 3, 3> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<3, Real> add(const Real (&x)[3], const Real (&y)[3]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = two_sum(x[1], y[1], &t4);
    Real t6;
    const Real t5 = two_sum(x[2], y[2], &t6);
    Real t8;
    const Real t7 = fast_two_sum(t1, t3, &t8);
    const Real t9 = t2 + t6;
    Real t11;
    const Real t10 = two_sum(t4, t5, &t11);
    Real t13;
    const Real t12 = fast_two_sum(t7, t10, &t13);
    Real t15;
    const Real t14 = two_sum(t9, t8, &t15);
    const Real t16 = t15 + t11;
    Real t18;
    const Real t17 = two_sum(t16, t13, &t18);
    Real t20;
    const Real t19 = two_sum(t14, t17, &t20);
    Real t22;
    const Real t21 = fast_two_sum(t12, t19, &t22);
    const Real t23 = t20 + t18;
    Real t25;
    const Real t24 = fast_two_sum(t22, t23, &t25);
    Real t27;
    const Real t26 = fast_two_sum(t21, t24, &t27);
    Real t29;
    const Real t28 = fast_two_sum(t27, t25, &t29);
    multi_float<3, Real> r;
    r.v[0] = t26;
    r.v[1] = t28;
    r.v[2] = t29;
    return r;
  }
};

template<>
struct fpan<4, 1, 1> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<4, Real> add(const Real (&x)[1], const Real (&y)[1]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = fast_two_sum(t1, t2, &t4);
    Real t6;
    const Real t5 = fast_two_sum(t3, t4, &t6);
    Real t8;
    const Real t7 = fast_two_sum(t5, t6, &t8);
    multi_float<4, Real> r;
    r.v[0] = t7;
    r.v[1] = t8;
    r.v[2] = Real(0);
    r.v[3] = Real(0);
    return r;
  }
};

template<>
struct fpan<4, 1, 2> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<4, Real> add(const Real (&x)[1], const Real (&y)[2]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = fast_two_sum(t1, y[1], &t4);
    Real t6;
    const Real t5 = fast_two_sum(t3, t4, &t6);
    Real t8;
    const Real t7 = two_sum(t2, t6, &t8);
    Real t10;
    const Real t9 = fast_two_sum(t5, t7, &t10);
    Real t12;
    const Real t11 = fast_two_sum(t10, t8, &t12);
    Real t14;
    const Real t13 = fast_two_sum(t9, t11, &t14);
    Real t16;
    const Real t15 = fast_two_sum(t14, t12, &t16);
    Real t18;
    const Real t17 = fast_two_sum(t13, t15, &t18);
    Real t20;
    const Real t19 = fast_two_sum(t18, t16, &t20);
    multi_float<4, Real> r;
    r.v[0] = t17;
    r.v[1] = t19;
    r.v[2] = t20;
    r.v[3] = Real(0);
    return r;
  }
};

template<>
struct fpan<4, 1, 3> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<4, Real> add(const Real (&x)[1], const Real (&y)[3]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = fast_two_sum(t1, y[1], &t4);
    Real t6;
    const Real t5 = fast_two_sum(t4, y[2], &t6);
    Real t8;
    const Real t7 = fast_two_sum(t3, t5, &t8);
    Real t10;
    const Real t9 = two_sum(t2, t6, &t10);
    Real t12;
    const Real t11 = two_sum(t9, t8, &t12);
    Real t14;
    const Real t13 = fast_two_sum(t7, t11, &t14);
    Real t16;
    const Real t15 = two_sum(t12, t10, &t16);
    Real t18;
    const Real t17 = fast_two_sum(t14, t15, &t18);
    Real t20;
    const Real t19 = fast_two_sum(t13, t17, &t20);
    Real t22;
    const Real t21 = fast_two_sum(t18, t16, &t22);
    Real t24;
    const Real t23 = fast_two_sum(t20, t21, &t24);
    Real t26;
    const Real t25 = fast_two_sum(t19, t23, &t26);
    Real t28;
    const Real t27 = fast_two_sum(t24, t22, &t28);
    Real t30;
    const Real t29 = fast_two_sum(t26, t27, &t30);
    Real t32;
    const Real t31 = fast_two_sum(t30, t28, &t32);
    multi_float<4, Real> r;
    r.v[0] = t25;
    r.v[1] = t29;
    r.v[2] = t31;
    r.v[3] = t32;
    return r;
  }
};

template<>
struct fpan<4, 1, 4> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<4, Real> add(const Real (&x)[1], const Real (&y)[4]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = fast_two_sum(t1, y[1], &t4);
    Real t6;
    const Real t5 = fast_two_sum(t4, y[2], &t6);
    Real t8;
    const Real t7 = fast_two_sum(t3, t5, &t8);
    Real t10;
    const Real t9 = fast_two_sum(t6, y[3], &t10);
    Real t12;
    const Real t11 = two_sum(t2, t9, &t12);
    Real t14;
    const Real t13 = two_sum(t11, t8, &t14);
    Real t16;
    const Real t15 = two_sum(t12, t10, &t16);
    Real t18;
    const Real t17 = fast_two_sum(t7, t13, &t18);
    Real t20;
    const Real t19 = two_sum(t14, t15, &t20);
    Real t22;
    const Real t21 = fast_two_sum(t18, t19, &t22);
    Real t24;
    const Real t23 = two_sum(t20, t16, &t24);
    Real t26;
    const Real t25 = fast_two_sum(t17, t21, &t26);
    Real t28;
    const Real t27 = fast_two_sum(t22, t23, &t28);
    Real t30;
    const Real t29 = fast_two_sum(t26, t27, &t30);
    const Real t31 = t28 + t24;
    Real t33;
    const Real t32 = fast_two_sum(t25, t29, &t33);
    Real t35;
    const Real t34 = fast_two_sum(t30, t31, &t35);
    Real t37;
    const Real t36 = fast_two_sum(t33, t34, &t37);
    Real t39;
    const Real t38 = fast_two_sum(t37, t35, &t39);
    multi_float<4, Real> r;
    r.v[0] = t32;
    r.v[1] = t36;
    r.v[2] = t38;
    r.v[3] = t39;
    return r;
  }
};

template<>
struct fpan<4, 2, 1> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<4, Real> add(const Real (&x)[2], const Real (&y)[1]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = fast_two_sum(t1, x[1], &t4);
    Real t6;
    const Real t5 = fast_two_sum(t3, t4, &t6);
    Real t8;
    const Real t7 = two_sum(t2, t6, &t8);
    Real t10;
    const Real t9 = fast_two_sum(t5, t7, &t10);
    Real t12;
    const Real t11 = fast_two_sum(t10, t8, &t12);
    Real t14;
    const Real t13 = fast_two_sum(t9, t11, &t14);
    Real t16;
    const Real t15 = fast_two_sum(t14, t12, &t16);
    Real t18;
    const Real t17 = fast_two_sum(t13, t15, &t18);
    Real t20;
    const Real t19 = fast_two_sum(t18, t16, &t20);
    multi_float<4, Real> r;
    r.v[0] = t17;
    r.v[1] = t19;
    r.v[2] = t20;
    r.v[3] = Real(0);
    return r;
  }
};

template<>
struct fpan<4, 2, 2> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<4, Real> add(const Real (&x)[2], const Real (&y)[2]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = two_sum(x[1], y[1], &t4);
    Real t6;
    const Real t5 = fast_two_sum(t1, t3, &t6);
    Real t8;
    const Real t7 = fast_two_sum(t6, t4, &t8);
    Real t10;
    const Real t9 = fast_two_sum(t5, t7, &t10);
    Real t12;
    const Real t11 = two_sum(t2, t8, &t12);
    Real t14;
    const Real t13 = two_sum(t11, t10, &t14);
    Real t16;
    const Real t15 = fast_two_sum(t9, t13, &t16);
    Real t18;
    const Real t17 = two_sum(t14, t12, &t18);
    Real t20;
    const Real t19 = fast_two_sum(t16, t17, &t20);
    Real t22;
    const Real t21 = fast_two_sum(t15, t19, &t22);
    Real t24;
    const Real t23 = fast_two_sum(t20, t18, &t24);
    Real t26;
    const Real t25 = fast_two_sum(t22, t23, &t26);
    Real t28;
    const Real t27 = fast_two_sum(t21, t25, &t28);
    Real t30;
    const Real t29 = fast_two_sum(t26, t24, &t30);
    Real t32;
    const Real t31 = fast_two_sum(t28, t29, &t32);
    Real t34;
    const Real t33 = fast_two_sum(t32, t30, &t34);
    multi_float<4, Real> r;
    r.v[0] = t27;
    r.v[1] = t31;
    r.v[2] = t33;
    r.v[3] = t34;
    return r;
  }
};

template<>
struct fpan<4, 2, 3> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<4, Real> add(const Real (&x)[2], const Real (&y)[3]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = two_sum(x[1], y[1], &t4);
    Real t6;
    const Real t5 = fast_two_sum(t1, t3, &t6);
    Real t8;
    const Real t7 = two_sum(t4, y[2], &t8);
    Real t10;
    const Real t9 = fast_two_sum(t6, t7, &t10);
    Real t12;
    const Real t11 = fast_two_sum(t5, t9, &t12);
    Real t14;
    const Real t13 = fast_two_sum(t10, t8, &t14);
    Real t16;
    const Real t15 = two_sum(t2, t13, &t16);
    Real t18;
    const Real t17 = two_sum(t15, t12, &t18);
    Real t20;
    const Real t19 = two_sum(t16, t14, &t20);
    Real t22;
    const Real t21 = fast_two_sum(t11, t17, &t22);
    Real t24;
    const Real t23 = two_sum(t18, t19, &t24);
    Real t26;
    const Real t25 = fast_two_sum(t22, t23, &t26);
    Real t28;
    const Real t27 = two_sum(t24, t20, &t28);
    Real t30;
    const Real t29 = fast_two_sum(t21, t25, &t30);
    Real t32;
    const Real t31 = fast_two_sum(t26, t27, &t32);
    Real t34;
    const Real t33 = fast_two_sum(t30, t31, &t34);
    const Real t35 = t32 + t28;
    Real t37;
    const Real t36 = fast_two_sum(t29, t33, &t37);
    Real t39;
    const Real t38 = fast_two_sum(t34, t35, &t39);
    Real t41;
    const Real t40 = fast_two_sum(t37, t38, &t41);
    Real t43;
    const Real t42 = fast_two_sum(t41, t39, &t43);
    multi_float<4, Real> r;
    r.v[0] = t36;
    r.v[1] = t40;
    r.v[2] = t42;
    r.v[3] = t43;
    return r;
  }
};

template<>
struct fpan<4, 2, 4> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<4, Real> add(const Real (&x)[2], const Real (&y)[4]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = two_sum(x[1], y[1], &t4);
    Real t6;
    const Real t5 = fast_two_sum(t1, t3, &t6);
    Real t8;
    const Real t7 = two_sum(t4, y[2], &t8);
    Real t10;
    const Real t9 = fast_two_sum(t6, t7, &t10);
    Real t12;
    const Real t11 = two_sum(t8, y[3], &t12);
    Real t14;
    const Real t13 = fast_two_sum(t5, t9, &t14);
    Real t16;
    const Real t15 = fast_two_sum(t10, t11, &t16);
    Real t18;
    const Real t17 = two_sum(t2, t15, &t18);
    const Real t19 = t16 + t12;
    Real t21;
    const Real t20 = two_sum(t17, t14, &t21);
    Real t23;
    const Real t22 = two_sum(t18, t19, &t23);
    Real t25;
    const Real t24 = fast_two_sum(t13, t20, &t25);
    Real t27;
    const Real t26 = two_sum(t21, t22, &t27);
    Real t29;
    const Real t28 = fast_two_sum(t25, t26, &t29);
    Real t31;
    const Real t30 = two_sum(t27, t23, &t31);
    Real t33;
    const Real t32 = fast_two_sum(t24, t28, &t33);
    Real t35;
    const Real t34 = fast_two_sum(t29, t30, &t35);
    Real t37;
    const Real t36 = fast_two_sum(t33, t34, &t37);
    const Real t38 = t35 + t31;
    Real t40;
    const Real t39 = fast_two_sum(t32, t36, &t40);
    Real t42;
    const Real t41 = fast_two_sum(t37, t38, &t42);
    Real t44;
    const Real t43 = fast_two_sum(t40, t41, &t44);
    Real t46;
    const Real t45 = fast_two_sum(t44, t42, &t46);
    multi_float<4, Real> r;
    r.v[0] = t39;
    r.v[1] = t43;
    r.v[2] = t45;
    r.v[3] = t46;
    return r;
  }
};

template<>
struct fpan<4, 3, 1> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<4, Real> add(const Real (&x)[3], const Real (&y)[1]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = fast_two_sum(t1, x[1], &t4);
    Real t6;
    const Real t5 = fast_two_sum(t4, x[2], &t6);
    Real t8;
    const Real t7 = fast_two_sum(t3, t5, &t8);
    Real t10;
    const Real t9 = two_sum(t2, t6, &t10);
    Real t12;
    const Real t11 = two_sum(t9, t8, &t12);
    Real t14;
    const Real t13 = fast_two_sum(t7, t11, &t14);
    Real t16;
    const Real t15 = two_sum(t12, t10, &t16);
    Real t18;
    const Real t17 = fast_two_sum(t14, t15, &t18);
    Real t20;
    const Real t19 = fast_two_sum(t13, t17, &t20);
    Real t22;
    const Real t21 = fast_two_sum(t18, t16, &t22);
    Real t24;
    const Real t23 = fast_two_sum(t20, t21, &t24);
    Real t26;
    const Real t25 = fast_two_sum(t19, t23, &t26);
    Real t28;
    const Real t27 = fast_two_sum(t24, t22, &t28);
    Real t30;
    const Real t29 = fast_two_sum(t26, t27, &t30);
    Real t32;
    const Real t31 = fast_two_sum(t30, t28, &t32);
    multi_float<4, Real> r;
    r.v[0] = t25;
    r.v[1] = t29;
    r.v[2] = t31;
    r.v[3] = t32;
    return r;
  }
};

template<>
struct fpan<4, 3, 2> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<4, Real> add(const Real (&x)[3], const Real (&y)[2]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = two_sum(x[1], y[1], &t4);
    Real t6;
    const Real t5 = fast_two_sum(t1, t3, &t6);
    Real t8;
    const Real t7 = two_sum(t4, x[2], &t8);
    Real t10;
    const Real t9 = fast_two_sum(t6, t7, &t10);
    Real t12;
    const Real t11 = fast_two_sum(t5, t9, &t12);
    Real t14;
    const Real t13 = fast_two_sum(t10, t8, &t14);
    Real t16;
    const Real t15 = two_sum(t2, t13, &t16);
    Real t18;
    const Real t17 = two_sum(t15, t12, &t18);
    Real t20;
    const Real t19 = two_sum(t16, t14, &t20);
    Real t22;
    const Real t21 = fast_two_sum(t11, t17, &t22);
    Real t24;
    const Real t23 = two_sum(t18, t19, &t24);
    Real t26;
    const Real t25 = fast_two_sum(t22, t23, &t26);
    Real t28;
    const Real t27 = two_sum(t24, t20, &t28);
    Real t30;
    const Real t29 = fast_two_sum(t21, t25, &t30);
    Real t32;
    const Real t31 = fast_two_sum(t26, t27, &t32);
    Real t34;
    const Real t33 = fast_two_sum(t30, t31, &t34);
    const Real t35 = t32 + t28;
    Real t37;
    const Real t36 = fast_two_sum(t29, t33, &t37);
    Real t39;
    const Real t38 = fast_two_sum(t34, t35, &t39);
    Real t41;
    const Real t40 = fast_two_sum(t37, t38, &t41);
    Real t43;
    const Real t42 = fast_two_sum(t41, t39, &t43);
    multi_float<4, Real> r;
    r.v[0] = t36;
    r.v[1] = t40;
    r.v[2] = t42;
    r.v[3] = t43;
    return r;
  }
};

template<>
struct fpan<4, 3, 3> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<4, Real> add(const Real (&x)[3], const Real (&y)[3]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = two_sum(x[1], y[1], &t4);
    Real t6;
    const Real t5 = two_sum(x[2], y[2], &t6);
    Real t8;
    const Real t7 = fast_two_sum(t1, t3, &t8);
    Real t10;
    const Real t9 = two_sum(t4, t5, &t10);
    Real t12;
    const Real t11 = fast_two_sum(t8, t9, &t12);
    Real t14;
    const Real t13 = two_sum(t10, t6, &t14);
    Real t16;
    const Real t15 = fast_two_sum(t7, t11, &t16);
    Real t18;
    const Real t17 = fast_two_sum(t12, t13, &t18);
    Real t20;
    const Real t19 = two_sum(t2, t17, &t20);
    const Real t21 = t18 + t14;
    Real t23;
    const Real t22 = two_sum(t19, t16, &t23);
    Real t25;
    const Real t24 = two_sum(t20, t21, &t25);
    Real t27;
    const Real t26 = fast_two_sum(t15, t22, &t27);
    Real t29;
    const Real t28 = two_sum(t23, t24, &t29);
    Real t31;
    const Real t30 = fast_two_sum(t27, t28, &t31);
    Real t33;
    const Real t32 = two_sum(t29, t25, &t33);
    Real t35;
    const Real t34 = fast_two_sum(t26, t30, &t35);
    Real t37;
    const Real t36 = fast_two_sum(t31, t32, &t37);
    Real t39;
    const Real t38 = fast_two_sum(t35, t36, &t39);
    const Real t40 = t37 + t33;
    Real t42;
    const Real t41 = fast_two_sum(t34, t38, &t42);
    Real t44;
    const Real t43 = fast_two_sum(t39, t40, &t44);
    Real t46;
    const Real t45 = fast_two_sum(t42, t43, &t46);
    Real t48;
    const Real t47 = fast_two_sum(t46, t44, &t48);
    multi_float<4, Real> r;
    r.v[0] = t41;
    r.v[1] = t45;
    r.v[2] = t47;
    r.v[3] = t48;
    return r;
  }
};

template<>
struct fpan<4, 3, 4> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<4, Real> add(const Real (&x)[3], const Real (&y)[4]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = two_sum(x[1], y[1], &t4);
    Real t6;
    const Real t5 = two_sum(x[2], y[2], &t6);
    Real t8;
    const Real t7 = fast_two_sum(t1, t3, &t8);
    Real t10;
    const Real t9 = two_sum(t4, t5, &t10);
    Real t12;
    const Real t11 = two_sum(t6, y[3], &t12);
    Real t14;
    const Real t13 = two_sum(t2, t12, &t14);
    Real t16;
    const Real t15 = fast_two_sum(t8, t9, &t16);
    Real t18;
    const Real t17 = two_sum(t10, t11, &t18);
    Real t20;
    const Real t19 = fast_two_sum(t7, t15, &t20);
    Real t22;
    const Real t21 = fast_two_sum(t16, t17, &t22);
    Real t24;
    const Real t23 = two_sum(t13, t21, &t24);
    Real t26;
    const Real t25 = fast_two_sum(t20, t14, &t26);
    const Real t27 = t22 + t18;
    Real t29;
    const Real t28 = two_sum(t23, t25, &t29);
    Real t31;
    const Real t30 = two_sum(t24, t27, &t31);
    Real t33;
    const Real t32 = fast_two_sum(t19, t28, &t33);
    Real t35;
    const Real t34 = two_sum(t29, t30, &t35);
    const Real t36 = t31 + t26;
    Real t38;
    const Real t37 = fast_two_sum(t33, t34, &t38);
    Real t40;
    const Real t39 = two_sum(t35, t36, &t40);
    Real t42;
    const Real t41 = fast_two_sum(t32, t37, &t42);
    Real t44;
    const Real t43 = fast_two_sum(t38, t39, &t44);
    Real t46;
    const Real t45 = fast_two_sum(t42, t43, &t46);
    const Real t47 = t44 + t40;
    Real t49;
    const Real t48 = fast_two_sum(t41, t45, &t49);
    Real t51;
    const Real t50 = fast_two_sum(t46, t47, &t51);
    Real t53;
    const Real t52 = fast_two_sum(t49, t50, &t53);
    Real t55;
    const Real t54 = fast_two_sum(t53, t51, &t55);
    multi_float<4, Real> r;
    r.v[0] = t48;
    r.v[1] = t52;
    r.v[2] = t54;
    r.v[3] = t55;
    return r;
  }
};

template<>
struct fpan<4, 4, 1> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<4, Real> add(const Real (&x)[4], const Real (&y)[1]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = fast_two_sum(t1, x[1], &t4);
    Real t6;
    const Real t5 = fast_two_sum(t4, x[2], &t6);
    Real t8;
    const Real t7 = fast_two_sum(t3, t5, &t8);
    Real t10;
    const Real t9 = fast_two_sum(t6, x[3], &t10);
    Real t12;
    const Real t11 = two_sum(t2, t9, &t12);
    Real t14;
    const Real t13 = two_sum(t11, t8, &t14);
    Real t16;
    const Real t15 = two_sum(t12, t10, &t16);
    Real t18;
    const Real t17 = fast_two_sum(t7, t13, &t18);
    Real t20;
    const Real t19 = two_sum(t14, t15, &t20);
    Real t22;
    const Real t21 = fast_two_sum(t18, t19, &t22);
    Real t24;
    const Real t23 = two_sum(t20, t16, &t24);
    Real t26;
    const Real t25 = fast_two_sum(t17, t21, &t26);
    Real t28;
    const Real t27 = fast_two_sum(t22, t23, &t28);
    Real t30;
    const Real t29 = fast_two_sum(t26, t27, &t30);
    const Real t31 = t28 + t24;
    Real t33;
    const Real t32 = fast_two_sum(t25, t29, &t33);
    Real t35;
    const Real t34 = fast_two_sum(t30, t31, &t35);
    Real t37;
    const Real t36 = fast_two_sum(t33, t34, &t37);
    Real t39;
    const Real t38 = fast_two_sum(t37, t35, &t39);
    multi_float<4, Real> r;
    r.v[0] = t32;
    r.v[1] = t36;
    r.v[2] = t38;
    r.v[3] = t39;
    return r;
  }
};

template<>
struct fpan<4, 4, 2> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<4, Real> add(const Real (&x)[4], const Real (&y)[2]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = two_sum(x[1], y[1], &t4);
    Real t6;
    const Real t5 = fast_two_sum(t1, t3, &t6);
    Real t8;
    const Real t7 = two_sum(t4, x[2], &t8);
    Real t10;
    const Real t9 = fast_two_sum(t6, t7, &t10);
    Real t12;
    const Real t11 = two_sum(t8, x[3], &t12);
    Real t14;
    const Real t13 = fast_two_sum(t5, t9, &t14);
    Real t16;
    const Real t15 = fast_two_sum(t10, t11, &t16);
    Real t18;
    const Real t17 = two_sum(t2, t15, &t18);
    const Real t19 = t16 + t12;
    Real t21;
    const Real t20 = two_sum(t17, t14, &t21);
    Real t23;
    const Real t22 = two_sum(t18, t19, &t23);
    Real t25;
    const Real t24 = fast_two_sum(t13, t20, &t25);
    Real t27;
    const Real t26 = two_sum(t21, t22, &t27);
    Real t29;
    const Real t28 = fast_two_sum(t25, t26, &t29);
    Real t31;
    const Real t30 = two_sum(t27, t23, &t31);
    Real t33;
    const Real t32 = fast_two_sum(t24, t28, &t33);
    Real t35;
    const Real t34 = fast_two_sum(t29, t30, &t35);
    Real t37;
    const Real t36 = fast_two_sum(t33, t34, &t37);
    const Real t38 = t35 + t31;
    Real t40;
    const Real t39 = fast_two_sum(t32, t36, &t40);
    Real t42;
    const Real t41 = fast_two_sum(t37, t38, &t42);
    Real t44;
    const Real t43 = fast_two_sum(t40, t41, &t44);
    Real t46;
    const Real t45 = fast_two_sum(t44, t42, &t46);
    multi_float<4, Real> r;
    r.v[0] = t39;
    r.v[1] = t43;
    r.v[2] = t45;
    r.v[3] = t46;
    return r;
  }
};

template<>
struct fpan<4, 4, 3> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<4, Real> add(const Real (&x)[4], const Real (&y)[3]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = two_sum(x[1], y[1], &t4);
    Real t6;
    const Real t5 = two_sum(x[2], y[2], &t6);
    Real t8;
    const Real t7 = fast_two_sum(t1, t3, &t8);
    Real t10;
    const Real t9 = two_sum(t4, t5, &t10);
    Real t12;
    const Real t11 = two_sum(t6, x[3], &t12);
    Real t14;
    const Real t13 = two_sum(t2, t12, &t14);
    Real t16;
    const Real t15 = fast_two_sum(t8, t9, &t16);
    Real t18;
    const Real t17 = two_sum(t10, t11, &t18);
    Real t20;
    const Real t19 = fast_two_sum(t7, t15, &t20);
    Real t22;
    const Real t21 = fast_two_sum(t16, t17, &t22);
    Real t24;
    const Real t23 = two_sum(t13, t21, &t24);
    Real t26;
    const Real t25 = fast_two_sum(t20, t14, &t26);
    const Real t27 = t22 + t18;
    Real t29;
    const Real t28 = two_sum(t23, t25, &t29);
    Real t31;
    const Real t30 = two_sum(t24, t27, &t31);
    Real t33;
    const Real t32 = fast_two_sum(t19, t28, &t33);
    Real t35;
    const Real t34 = two_sum(t29, t30, &t35);
    const Real t36 = t31 + t26;
    Real t38;
    const Real t37 = fast_two_sum(t33, t34, &t38);
    Real t40;
    const Real t39 = two_sum(t35, t36, &t40);
    Real t42;
    const Real t41 = fast_two_sum(t32, t37, &t42);
    Real t44;
    const Real t43 = fast_two_sum(t38, t39, &t44);
    Real t46;
    const Real t45 = fast_two_sum(t42, t43, &t46);
    const Real t47 = t44 + t40;
    Real t49;
    const Real t48 = fast_two_sum(t41, t45, &t49);
    Real t51;
    const Real t50 = fast_two_sum(t46, t47, &t51);
    Real t53;
    const Real t52 = fast_two_sum(t49, t50, &t53);
    Real t55;
    const Real t54 = fast_two_sum(t53, t51, &t55);
    multi_float<4, Real> r;
    r.v[0] = t48;
    r.v[1] = t52;
    r.v[2] = t54;
    r.v[3] = t55;
    return r;
  }
};

template<>
struct fpan<4, 4, 4> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<4, Real> add(const Real (&x)[4], const Real (&y)[4]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_sum(x[0], y[0], &t2);
    Real t4;
    const Real t3 = two_sum(x[1], y[1], &t4);
    Real t6;
    const Real t5 = two_sum(x[2], y[2], &t6);
    Real t8;
    const Real t7 = two_sum(x[3], y[3], &t8);
    Real t10;
    const Real t9 = fast_two_sum(t1, t3, &t10);
    const Real t11 = t2 + t8;
    Real t13;
    const Real t12 = two_sum(t4, t5, &t13);
    Real t15;
    const Real t14 = two_sum(t6, t7, &t15);
    Real t17;
    const Real t16 = two_sum(t11, t15, &t17);
    Real t19;
    const Real t18 = fast_two_sum(t10, t12, &t19);
    Real t21;
    const Real t20 = two_sum(t13, t14, &t21);
    Real t23;
    const Real t22 = fast_two_sum(t9, t18, &t23);
    Real t25;
    const Real t24 = fast_two_sum(t19, t20, &t25);
    Real t27;
    const Real t26 = two_sum(t16, t24, &t27);
    Real t29;
    const Real t28 = fast_two_sum(t23, t17, &t29);
    const Real t30 = t25 + t21;
    Real t32;
    const Real t31 = two_sum(t26, t28, &t32);
    Real t34;
    const Real t33 = two_sum(t27, t30, &t34);
    Real t36;
    const Real t35 = fast_two_sum(t22, t31, &t36);
    Real t38;
    const Real t37 = two_sum(t32, t33, &t38);
    const Real t39 = t34 + t29;
    Real t41;
    const Real t40 = fast_two_sum(t36, t37, &t41);
    Real t43;
    const Real t42 = two_sum(t38, t39, &t43);
    Real t45;
    const Real t44 = fast_two_sum(t35, t40, &t45);
    Real t47;
    const Real t46 = fast_two_sum(t41, t42, &t47);
    Real t49;
    const Real t48 = fast_two_sum(t45, t46, &t49);
    const Real t50 = t47 + t43;
    Real t52;
    const Real t51 = fast_two_sum(t44, t48, &t52);
    Real t54;
    const Real t53 = fast_two_sum(t49, t50, &t54);
    Real t56;
    const Real t55 = fast_two_sum(t52, t53, &t56);
    Real t58;
    const Real t57 = fast_two_sum(t56, t54, &t58);
    multi_float<4, Real> r;
    r.v[0] = t51;
    r.v[1] = t55;
    r.v[2] = t57;
    r.v[3] = t58;
    return r;
  }
};

template<int Terms, int TermsA, int TermsB>
struct fpan_mul;

template<>
struct fpan_mul<3, 3, 3> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<3, Real> mul(const Real (&x)[3], const Real (&y)[3]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_prod(x[0], y[0], &t2);
    Real t4;
    const Real t3 = two_prod(x[0], y[1], &t4);
    Real t6;
    const Real t5 = two_prod(x[1], y[0], &t6);
    const Real t7 = mul_rn(x[0], y[2]);
    const Real t8 = mul_rn(x[1], y[1]);
    const Real t9 = mul_rn(x[2], y[0]);
    Real t11;
    const Real t10 = two_sum(t3, t5, &t11);
    const Real t12 = t4 + t6;
    const Real t13 = t7 + t9;
    Real t15;
    const Real t14 = two_sum(t2, t10, &t15);
    const Real t16 = t13 + t8;
    Real t18;
    const Real t17 = fast_two_sum(t1, t14, &t18);
    const Real t19 = t15 + t11;
    const Real t20 = t12 + t16;
    const Real t21 = t19 + t20;
    Real t23;
    const Real t22 = two_sum(t18, t21, &t23);
    Real t25;
    const Real t24 = fast_two_sum(t17, t22, &t25);
    Real t27;
    const Real t26 = fast_two_sum(t25, t23, &t27);
    Real t29;
    const Real t28 = fast_two_sum(t24, t26, &t29);
    multi_float<3, Real> r;
    r.v[0] = t28;
    r.v[1] = t29;
    r.v[2] = t27;
    return r;
  }
};

template<>
struct fpan_mul<3, 3, 1> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<3, Real> mul(const Real (&x)[3], const Real (&y)[1]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_prod(x[0], y[0], &t2);
    Real t4;
    const Real t3 = two_prod(x[1], y[0], &t4);
    const Real t5 = mul_rn(x[2], y[0]);
    Real t7;
    const Real t6 = two_sum(t2, t3, &t7);
    Real t9;
    const Real t8 = fast_two_sum(t1, t6, &t9);
    const Real t10 = t4 + t5;
    const Real t11 = t7 + t10;
    Real t13;
    const Real t12 = two_sum(t9, t11, &t13);
    Real t15;
    const Real t14 = fast_two_sum(t8, t12, &t15);
    Real t17;
    const Real t16 = fast_two_sum(t15, t13, &t17);
    Real t19;
    const Real t18 = fast_two_sum(t14, t16, &t19);
    multi_float<3, Real> r;
    r.v[0] = t18;
    r.v[1] = t19;
    r.v[2] = t17;
    return r;
  }
};

template<>
struct fpan_mul<4, 4, 4> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<4, Real> mul(const Real (&x)[4], const Real (&y)[4]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_prod(x[0], y[0], &t2);
    Real t4;
    const Real t3 = two_prod(x[0], y[1], &t4);
    Real t6;
    const Real t5 = two_prod(x[1], y[0], &t6);
    Real t8;
    const Real t7 = two_prod(x[0], y[2], &t8);
    Real t10;
    const Real t9 = two_prod(x[1], y[1], &t10);
    Real t12;
    const Real t11 = two_prod(x[2], y[0], &t12);
    const Real t13 = mul_rn(x[0], y[3]);
    const Real t14 = mul_rn(x[1], y[2]);
    const Real t15 = mul_rn(x[2], y[1]);
    const Real t16 = mul_rn(x[3], y[0]);
    Real t18;
    const Real t17 = two_sum(t3, t5, &t18);
    Real t20;
    const Real t19 = two_sum(t4, t6, &t20);
    Real t22;
    const Real t21 = two_sum(t7, t11, &t22);
    const Real t23 = t8 + t12;
    const Real t24 = t13 + t16;
    const Real t25 = t14 + t15;
    Real t27;
    const Real t26 = two_sum(t2, t17, &t27);
    Real t29;
    const Real t28 = two_sum(t19, t9, &t29);
    const Real t30 = t20 + t23;
    const Real t31 = t22 + t10;
    const Real t32 = t24 + t25;
    Real t34;
    const Real t33 = fast_two_sum(t1, t26, &t34);
    Real t36;
    const Real t35 = fast_two_sum(t27, t18, &t36);
    Real t38;
    const Real t37 = two_sum(t28, t21, &t38);
    const Real t39 = t30 + t32;
    const Real t40 = t29 + t31;
    Real t42;
    const Real t41 = two_sum(t35, t37, &t42);
    const Real t43 = t36 + t40;
    const Real t44 = t39 + t38;
    const Real t45 = t43 + t42;
    Real t47;
    const Real t46 = two_sum(t41, t45, &t47);
    Real t49;
    const Real t48 = two_sum(t34, t46, &t49);
    const Real t50 = t47 + t44;
    Real t52;
    const Real t51 = fast_two_sum(t33, t48, &t52);
    Real t54;
    const Real t53 = two_sum(t49, t50, &t54);
    Real t56;
    const Real t55 = two_sum(t52, t53, &t56);
    Real t58;
    const Real t57 = fast_two_sum(t51, t55, &t58);
    Real t60;
    const Real t59 = fast_two_sum(t56, t54, &t60);
    Real t62;
    const Real t61 = fast_two_sum(t58, t59, &t62);
    Real t64;
    const Real t63 = fast_two_sum(t57, t61, &t64);
    Real t66;
    const Real t65 = fast_two_sum(t62, t60, &t66);
    Real t68;
    const Real t67 = fast_two_sum(t64, t65, &t68);
    Real t70;
    const Real t69 = fast_two_sum(t68, t66, &t70);
    multi_float<4, Real> r;
    r.v[0] = t63;
    r.v[1] = t67;
    r.v[2] = t69;
    r.v[3] = t70;
    return r;
  }
};

template<>
struct fpan_mul<4, 4, 1> {
  template<typename Real>
  AOARASHI_HOST_DEVICE static constexpr multi_float<4, Real> mul(const Real (&x)[4], const Real (&y)[1]) AOARASHI_AMP {
    AOARASHI_PREAMBLE
    Real t2;
    const Real t1 = two_prod(x[0], y[0], &t2);
    Real t4;
    const Real t3 = two_prod(x[1], y[0], &t4);
    Real t6;
    const Real t5 = two_prod(x[2], y[0], &t6);
    const Real t7 = mul_rn(x[3], y[0]);
    Real t9;
    const Real t8 = two_sum(t2, t3, &t9);
    Real t11;
    const Real t10 = fast_two_sum(t1, t8, &t11);
    Real t13;
    const Real t12 = two_sum(t4, t5, &t13);
    const Real t14 = t6 + t7;
    Real t16;
    const Real t15 = two_sum(t9, t12, &t16);
    const Real t17 = t14 + t13;
    Real t19;
    const Real t18 = two_sum(t15, t16, &t19);
    Real t21;
    const Real t20 = two_sum(t11, t18, &t21);
    const Real t22 = t19 + t17;
    Real t24;
    const Real t23 = fast_two_sum(t10, t20, &t24);
    Real t26;
    const Real t25 = two_sum(t21, t22, &t26);
    Real t28;
    const Real t27 = two_sum(t24, t25, &t28);
    Real t30;
    const Real t29 = fast_two_sum(t23, t27, &t30);
    Real t32;
    const Real t31 = fast_two_sum(t28, t26, &t32);
    Real t34;
    const Real t33 = fast_two_sum(t30, t31, &t34);
    Real t36;
    const Real t35 = fast_two_sum(t29, t33, &t36);
    Real t38;
    const Real t37 = fast_two_sum(t34, t32, &t38);
    Real t40;
    const Real t39 = fast_two_sum(t36, t37, &t40);
    Real t42;
    const Real t41 = fast_two_sum(t40, t38, &t42);
    multi_float<4, Real> r;
    r.v[0] = t35;
    r.v[1] = t39;
    r.v[2] = t41;
    r.v[3] = t42;
    return r;
  }
};
