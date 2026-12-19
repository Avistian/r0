/* Approximate powered distances for screening and the low-mass EM tail.
 * For FP32 magnitudes m = 1.5 * 2^e * (1+z), |z| <= 1/3, tabulate
 * (1.5 * 2^e)^p, then evaluate the binomial series about z=0. The Python
 * caller widens the candidate set and resolves ties with torch.cdist.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline float term(float d,const float *scale,const float *c) {
    uint32_t bits;
    memcpy(&bits,&d,4);
    float z=((float)(bits & 0x7fffffu)-4194304.f)*(1.f/12582912.f);
    float v=c[8];
    for(int k=7;k>=0;--k) v=c[k]+v*z;
    return scale[(bits>>23)&255]*v;
}

static void coefficients(float *scale,float *c,float p) {
    scale[0]=0.f;
    scale[255]=INFINITY;
    for(int e=1;e<255;++e) scale[e]=(float)pow(ldexp(1.5,e-127),(double)p);
    c[0]=1.f;
    for(int k=1;k<=8;++k) c[k]=c[k-1]*((p+1.f)-k)/k;
}

void shortlist(float *restrict result, const float *restrict x,
               const float *restrict y, size_t rows, size_t centers,
               size_t width, float p) {
    float scale[256],c[9];
    coefficients(scale,c,p);
    for (size_t r=0;r<rows;++r) {
        for (size_t i=0;i<centers;++i) {
            float sum=0;
            #pragma omp simd reduction(+:sum)
            for(size_t j=0;j<width;++j) {
                float d=x[r*width+j]-y[i*width+j];
                sum+=term(d,scale,c);
            }
            result[r*centers+i]=sum;
        }
    }
}

/* Only the index is needed for categorical emissions. Accumulate in
 * row tiles, never materializing the full pairwise matrix. Negative
 * indices ask the caller to resolve an ambiguous rank with the oracle.
 */
size_t choose(int64_t *restrict result, const float *restrict x, const float *restrict y,
              size_t rows, size_t centers, size_t width, float p, float slack) {
    enum { TILE=128 };
    float scale[256],c[9],best[TILE],second[TILE],dist[TILE];
    size_t unclear=0;
    coefficients(scale,c,p);
    for (size_t base=0;base<rows;base+=TILE) {
        size_t m=rows-base<TILE?rows-base:TILE;
        for (size_t r=0;r<m;++r) {
            result[base+r]=0;
            best[r]=second[r]=INFINITY;
        }
        for (size_t i=0;i<centers;++i) {
            const float *center=y+i*width;
            if(width<=16) {
                memset(dist,0,m*sizeof(float));
                for (size_t j=0;j<width;++j) {
                    const float *col=x+j*rows+base;
                    #pragma omp simd
                    for(size_t r=0;r<m;++r)
                        dist[r]+=term(col[r]-center[j],scale,c);
                }
            } else {
                for (size_t r=0;r<m;++r) {
                    const float *row=x+(base+r)*width;
                    float sum=0;
                    if (width>=96) {
                        /* All powers are non-negative. A losing partial sum
                         * above the whole tie band cannot be competitive. */
                        float stop=best[r]*(1+slack)+1.e-14f*width;
                        size_t j=0;
                        for (;j+64<=width;j+=64) {
                            float partial=0;
                            #pragma omp simd reduction(+:partial)
                            for (size_t k=0;k<64;++k)
                                partial+=term(row[j+k]-center[j+k],scale,c);
                            sum+=partial;
                            if (sum>stop) break;
                        }
                        if (j+64>width) {
                            #pragma omp simd reduction(+:sum)
                            for (size_t k=j;k<width;++k)
                                sum+=term(row[k]-center[k],scale,c);
                        }
                    } else {
                        #pragma omp simd reduction(+:sum)
                        for (size_t j=0;j<width;++j)
                            sum+=term(row[j]-center[j],scale,c);
                    }
                    dist[r]=sum;
                }
            }
            for(size_t r=0;r<m;++r) {
                if(dist[r]<best[r]) {
                    second[r]=best[r];
                    best[r]=dist[r];
                    result[base+r]=(int64_t)i;
                } else if (dist[r]<second[r]) {
                    second[r]=dist[r];
                }
            }
        }
        for(size_t r=0;r<m;++r) {
            if(best[r]>1.e32f || second[r]<=best[r]*(1+slack)+1.e-14f*width) {
                result[base+r]=-1;
                ++unclear;
            }
        }
    }
    return unclear;
}

/* Direct fourth norms for dense EM assignments. Avoid cancellation between
 * large operands by subtracting first. Never materialize rows x centers x width. */
void fourth(float *restrict result, const float *restrict x,
            const float *restrict y, size_t rows, size_t centers,
            size_t width) {
    for (size_t base=0;base<centers;base+=16) {
        size_t stop=base+16<centers?base+16:centers;
        for (size_t r=0;r<rows;++r) {
            for (size_t i=base;i<stop;++i) {
                float sum=0;
                #pragma omp simd reduction(+:sum)
                for (size_t j=0;j<width;++j) {
                    float d=x[r*width+j]-y[i*width+j];
                    float square=d*d;
                    sum+=square*square;
                }
                result[r*centers+i]=sqrtf(sqrtf(sum));
            }
        }
    }
}
