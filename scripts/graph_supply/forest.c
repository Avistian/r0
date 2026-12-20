/* Single-thread dense extremely randomized trees for finite, bounded filter inputs.
 * Evaluate every proposed split in a single row-wise pass, with vector lanes
 * spanning different features. No sorting or per-candidate sample permutation.
 * Only held-out predictions leave the fitter. The Python oracle checks them
 * against the pinned sklearn ExtraTreesRegressor in the filter's FP32 domain.
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

enum { N=4096, D=512, K=10 };

typedef struct {
    int train_begin, train_end, held_begin, held_end, depth, known;
} Node;

static inline unsigned random31(uint32_t *s) {
    uint32_t v = *s ? *s : 1;
    v ^= v << 13;
    v ^= v >> 17;
    v ^= v << 5;
    *s = v;
    return v & 0x7fffffffu;
}

static inline void swap(int *a,int *b) {
    int t=*a;
    *a=*b;
    *b=t;
}

/* Given each feature's range, draw one cut per variable in the estimator's
 * random visitation order. The prefix contains inherited constant columns.
 * Their internal order never affects a cut and must persist across siblings.
 */
static int cuts(int *perm,int d,int known,const float *lo,const float *hi,
                float *threshold,uint32_t *state) {
    int active=d-known, skipped=0, fixed=known;
    while (active) {
        int lottery=(int)(random31(state) % (active+known-skipped));
        if (lottery < known-skipped) {
            ++skipped;
            continue;
        }
        int j=fixed+lottery-(known-skipped);
        int feature=perm[j];
        --active;
        if (hi[feature] <= lo[feature]+1.e-7f) {
            swap(perm+j,perm+fixed);
            ++fixed;
            continue;
        }
        swap(perm+j,perm+fixed+active);
        double range=(double)hi[feature]-lo[feature];
        double cut=lo[feature]+range*random31(state)/2147483647.;
        if(cut==hi[feature]) cut=lo[feature];
        /* A directed round-down enables FP32 <= without changing the branch. */
        float f=(float)cut;
        threshold[feature]=f>cut ? nextafterf(f,-INFINITY) : f;
    }
    return fixed;
}

static int partition(int *ids,int a,int end,const float *col,int step,float cut) {
    int p=a;
    for(int j=a;j<end;++j) {
        if(col[ids[j]*step]<=cut) {
            swap(ids+p,ids+j);
            ++p;
        }
    }
    return p;
}

static int tree(const float *x,const float *y,int n,int d,int k,int maxdepth,
                const int32_t *w,uint32_t state,double *output,int *votes) {
    int train[N], test[N], perm[D], cls[N], count[D], nt=0, nv=0;
    float lo[D],hi[D],threshold[D]={0};
    double left[K][D];
    Node todo[N];
    for(int j=0;j<d;++j) perm[j]=j;
    for(int r=0;r<n;++r) {
        if(!w[r]) {
            test[nv++]=r;
            continue;
        }
        train[nt++]=r;
        cls[r]=0;
        if(k>1) for(int c=1;c<k;++c) if(y[r*k+c]==1) cls[r]=c;
    }
    if(!nt) return 1;
    todo[0]=(Node){0,nt,0,nv,0,0};
    int pending=1;
    while(pending) {
        Node node=todo[--pending];
        double total[K]={0}, sum2=0;
        int mass=0;
        for(int p=node.train_begin;p<node.train_end;++p) {
            int r=train[p];
            mass+=w[r];
            double v=k>1?1.:y[r];
            total[cls[r]]+=w[r]*v;
            sum2+=w[r]*v*v;
        }
        double variance=sum2/mass;
        for(int c=0;c<k;++c) {
            double mean=total[c]/mass;
            variance-=mean*mean;
        }
        if(node.depth==maxdepth || node.train_end-node.train_begin<2 || variance<=k*DBL_EPSILON)
            goto leaf;
        for(int j=0;j<d;++j) { lo[j]=FLT_MAX; hi[j]=-FLT_MAX; }
        for(int p=node.train_begin;p<node.train_end;++p) {
            const float *row=x+train[p]*d;
            #pragma omp simd
            for(int j=0;j<d;++j) {
                lo[j]=row[j]<lo[j]?row[j]:lo[j];
                hi[j]=row[j]>hi[j]?row[j]:hi[j];
            }
        }
        int fixed=cuts(perm,d,node.known,lo,hi,threshold,&state);
        if(fixed==d) goto leaf;
        memset(count,0,d*sizeof(int));
        for(int c=0;c<k;++c) memset(left[c],0,d*sizeof(double));
        for(int p=node.train_begin;p<node.train_end;++p) {
            int r=train[p], times=w[r];
            const float *row=x+r*d;
            double label=k>1?1.:y[r], *dest=left[cls[r]];
            #pragma omp simd
            for(int j=0;j<d;++j) {
                int add=-(int)(row[j]<=threshold[j]) & times;
                count[j]+=add;
                dest[j]+=label*add;
            }
        }
        int winner=-1;
        double best=-INFINITY;
        for(int p=d-1;p>=fixed;--p) {
            int j=perm[p];
            int a=count[j],b=mass-a;
            if(!a || !b) continue;
            double aa=0,bb=0;
            for(int c=0;c<k;++c) {
                double u=left[c][j],v=total[c]-u;
                aa+=u*u;
                bb+=v*v;
            }
            double score=aa/a+bb/b;
            if(score>best) { best=score; winner=j; }
        }
        if(winner<0) goto leaf;
        int middle=partition(train,node.train_begin,node.train_end,x+winner,d,threshold[winner]);
        if(middle<=node.train_begin || middle>=node.train_end || pending+2>N) return 2;
        int split=partition(test,node.held_begin,node.held_end,x+winner,d,threshold[winner]);
        todo[pending++]=(Node){middle,node.train_end,split,node.held_end,node.depth+1,fixed};
        todo[pending++]=(Node){node.train_begin,middle,node.held_begin,split,node.depth+1,fixed};
        continue;
    leaf:
        for(int p=node.held_begin;p<node.held_end;++p) {
            int r=test[p];
            ++votes[r];
            for(int c=0;c<k;++c) output[r*k+c]+=total[c]/mass;
        }
    }
    return 0;
}

int predict_forest(const float *x,const float *y,int n,int d,int k,int trees,int depth,
                   const int32_t *weights,const uint32_t *seeds,float *result) {
    if (n<2 || n>N || d<1 || d>D || k<1 || k>K || trees<1 || trees>25 || depth<1 || depth>N)
        return 3;
    double output[N*K]={0};
    int votes[N]={0};
    for(int t=0;t<trees;++t) {
        int code=tree(x,y,n,d,k,depth,weights+t*n,seeds[t],output,votes);
        if(code) return code;
    }
    for(int r=0;r<n;++r) {
        double denominator=votes[r]?votes[r]:1;
        for(int c=0;c<k;++c) result[r*k+c]=(float)(output[r*k+c]/denominator);
    }
    return 0;
}
