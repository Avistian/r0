/* SIMD ranking pass only. The caller refines close decisions with the pinned kernel.
 * Inputs are finite contiguous FP32 matrices (rows, width) and (centers, width).
 * No cross-row scratch and no inner thread pool.
 */
#include <math.h>
#include <stddef.h>

void shortlist(float *restrict result, const float *restrict x,
               const float *restrict y, size_t rows, size_t centers,
               size_t width, float p) {
    for (size_t r = 0; r < rows; ++r) {
        for (size_t i = 0; i < centers; ++i) {
            float sum = 0;
            #pragma omp simd reduction(+:sum)
            for (size_t j = 0; j < width; ++j) {
                float d = fabsf(x[r * width + j] - y[i * width + j]);
                sum += exp2f(p * log2f(fmaxf(d, 1.e-36f)));
            }
            result[r * centers + i] = sum;
        }
    }
}
