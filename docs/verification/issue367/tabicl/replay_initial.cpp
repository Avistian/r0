// Reproduce the vectorized CPU random normal transform with ATen's installed header.
// Build on the aarch64 audit machine with GCC. Input and output are FP32 multiples of 16.
#include <cmath>
#include <cstring>
#include <cstddef>
using __m256 = float __attribute__((vector_size(32)));
using __m256i = int __attribute__((vector_size(32)));
using unsigned8 = unsigned __attribute__((vector_size(32)));
#define _mm256_add_epi32(a,b) ((a)+(b))
#define _mm256_sub_epi32(a,b) ((a)-(b))
#define _mm256_and_si256(a,b) ((a)&(b))
#define _mm256_andnot_si256(a,b) (~(a)&(b))
#define _mm256_slli_epi32(a,k) ((__m256i)((unsigned8)(a)<<(k)))
#define _mm256_srli_epi32(a,k) ((__m256i)((unsigned8)(a)>>(k)))
#define _mm256_cmpeq_epi32(a,b) ((a)==(b))
#define _mm256_castps_si256(a) ((__m256i)(a))
#define _mm256_castsi256_ps(a) ((__m256)(a))
#define _mm256_cvtepi32_ps(a) __builtin_convertvector((a), __m256)
#define _mm256_cvttps_epi32(a) __builtin_convertvector((a), __m256i)
#define _mm256_setzero_ps() __m256{}
#define _mm256_mul_ps(a,b) ((a)*(b))
#define _mm256_add_ps(a,b) ((a)+(b))
// The last term of the cosine series subtracts z/2 after rounding z/2.
// Keep the product on the left eligible for a fused multiply-subtract.
inline __m256 _mm256_sub_ps(__m256 a, __m256 b) {
    asm volatile("" : "+m" (b));
    return a-b;
}
#define _mm256_and_ps(a,b) ((__m256)((__m256i)(a)&(__m256i)(b)))
#define _mm256_andnot_ps(a,b) ((__m256)(~(__m256i)(a)&(__m256i)(b)))
#define _mm256_or_ps(a,b) ((__m256)((__m256i)(a)|(__m256i)(b)))
#define _mm256_xor_ps(a,b) ((__m256)((__m256i)(a)^(__m256i)(b)))
#define _mm256_max_ps(a,b) ((a)>(b)?(a):(b))
#define _mm256_min_ps(a,b) ((a)<(b)?(a):(b))
#define _CMP_GT_OS >
#define _CMP_LE_OS <=
#define _CMP_LT_OS <
#define _mm256_cmp_ps(a,b,mode) ((__m256)((a) mode (b)))
inline __m256 _mm256_floor_ps(__m256 x) {
    for (int k = 0; k < 8; ++k) x[k] = std::floor(x[k]);
    return x;
}
#define CPU_CAPABILITY_AVX2 1
#include <ATen/native/cpu/avx_mathfun.h>

extern "C" int normal(float *samples, size_t count) {
    if (!samples || count % 16) return -1;
    for (size_t j = 0; j < count; j += 16) {
        __m256 u, v, s, c;
        std::memcpy(&u, samples + j, 32);
        std::memcpy(&v, samples + j + 8, 32);
        __m256 r = -2.0f * log256_ps(1.0f - u);
        for (int k = 0; k < 8; ++k) r[k] = std::sqrt(r[k]);
        sincos256_ps(6.283185307179586f * v, &s, &c);
        c *= r;
        s *= r;
        for (int k = 0; k < 8; ++k) {
            samples[j + k] = std::fma(c[k], 1.f, 0.f);
            samples[j + k + 8] = std::fma(s[k], 1.f, 0.f);
        }
    }
    return 0;
}
