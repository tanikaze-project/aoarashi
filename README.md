# aoarashi

aoarashi is a header-only C++20 library for floating-point arithmetic beyond the precision of `float` and `double`. `aoarashi::multi_float<N, T>` holds a number as the unevaluated sum of `N` values of `T` (`float` or `double`), with arithmetic, square root and elementary functions.
It works on the host, in CUDA, and in the C++ AMP code of [Tanikaze](https://github.com/tanikaze-project/tanikaze).

```cpp
#include <aoarashi/multi_float_math.h> // multi_float.h for the arithmetic only

using quad_float = aoarashi::multi_float<4, float>;
quad_float x = quad_float::sum_of(1.0f, 0x1p-30f);
quad_float y = aoarashi::exp(x) / 3.0f + aoarashi::sqrt(x); // operands: multi_float or T
float hi = y.v[0];                                          // the terms, largest first
double d = static_cast<double>(y);
```

## Targets

| Target | Status |
|---|---|
| g++ 16.2, clang 23.1 (x86-64 Linux) | tested |
| MSVC 19.44 and 19.50 (x64) | tested |
| CUDA (nvcc 12.9) | tested |
| C++ AMP ([Tanikaze](https://github.com/tanikaze-project/tanikaze)) | tested |

## Compiler flags

C++20 or later is required.
Evaluating the larger functions in constant expressions can need a higher limit than the compiler's default.

| Compiler | Do not use | Limit for constant expressions |
|---|---|---|
| g++ | | `-fconstexpr-ops-limit=1099511627776` |
| clang | `-ffast-math`, `-ffp-contract=fast` (the latter is fine for CUDA) | `-fconstexpr-steps=2000000000` |
| nvcc | `--use_fast_math`, `-prec-div=false`, `-prec-sqrt=false` | `-Xcudafe --max_cost_constexpr_call=2000000000` |
| MSVC | | `/constexpr:steps2147483647` |

With g++, `-ffast-math` makes the whole program flush subnormal numbers to zero; add `-mno-daz-ftz` to keep them.

## Known limitations

- MSVC under `/fp:fast`: its constant evaluation does not round float operations to float, even inside `float_control(precise, on)` .
  The functions therefore refuse it: a constant expression that calls one is an error (C3615) that names `aoarashi::v0::details::constant_evaluation_is_inexact_under_fp_fast`.
  Run time works correctly even if `/fp:fast` .
- nvcc's constant evaluation rejects a double product that rounds to zero (an expression whose result underflows), which only the last terms of products near 2^-1075 meet, and `add_exp` of a double whose result is 2^-1075 exactly.

## License

MIT (`LICENSE`). `LICENSES/` holds the licenses of the code it took from: MultiFloats.jl.
