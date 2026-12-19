"""Direct Euclidean distance for overlapping raw windows, CPU.

Use each pointwise difference up to 96 times. Split a length-96 window
into a suffix of a 96-row block and a prefix of the next. Both partial
sums are accumulated by addition, never by subtracting two squared norms
or by subtracting nearly equal prefix sums. Vector lanes are query offsets.
The Python validation compares both layouts to direct SciPy distances.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
import numpy as np

SRC = r"""
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
using namespace std;
constexpr int W=96, V=64;
extern "C" void slide(const float *x, int H, int C, const float *y, int Q,
                     const int *outrow, float *out) {
    const int N=Q-W+1;
    // y is transposed, padded by V zeros on both sides
    for (int lag=-H; lag<N; lag+=V) {
        int lo=max(0,-lag-V+1),hi=min(H,Q-lag);
        int prev=-1;
        alignas(64) double d[W][V],suffix[W][V],acc[V];
        for (int b=lo; b<hi; b+=W) {
            int w=min(W,hi-b);
            for (int t=0; t<w; ++t) {
                int h=b+t;
                std::fill_n(d[t],V,0.);
                for (int c=0; c<C; ++c) {
                    const float *ys=y+size_t(c)*(Q+2*V)+V+h+lag;
                    double a=x[size_t(h)*C+c];
                    #pragma omp simd
                    for (int k=0; k<V; ++k) {
                        double diff=a-ys[k];
                        d[t][k]+=diff*diff;
                    }
                }
            }
            if(prev>=0){
                std::fill_n(acc,V,0.);
                for (int t=0; t<=min(w,W-1); ++t) {
                    int h=prev+t;
                    int row=outrow[h];
                    if(row>=0){
                        int j=h+lag;
                        float *r=out+size_t(row)*N;
                        int k0=max(0,-j),k1=min(V,N-j);
                        #pragma omp simd
                        for(int k=k0;k<k1;++k) r[j+k]=float(sqrt(acc[k]+suffix[t][k]));
                    }
                    if(t<w) {
                        #pragma omp simd
                        for(int k=0;k<V;++k) acc[k]+=d[t][k];
                    }
                }
            }
            if(w<W) break;
            std::fill_n(acc,V,0.);
            for(int t=W-1;t>=0;--t) {
                #pragma omp simd
                for(int k=0;k<V;++k) {
                    acc[k]+=d[t][k];
                    suffix[t][k]=acc[k];
                }
            }
            prev=b;
            int h=b,row=outrow[h];
            if(row>=0 && b+W==hi) {
               int j=h+lag;
               float *r=out+size_t(row)*N;
               for(int k=max(0,-j);k<min(V,N-j);++k) r[j+k]=float(sqrt(acc[k]));
            }
        }
    }
}
extern "C" void within(const float *x, int n, int D, float *out) {
    for(int i=0;i<n;++i){
        auto p=x+size_t(i)*D;
        out[i*n+i]=0;
        for(int j=0;j<i;++j) {
            auto q=x+size_t(j)*D;
            double acc=0;
            #pragma omp simd reduction(+:acc)
            for(int k=0;k<D;++k) {
                double v=double(p[k])-q[k];
                acc+=v*v;
            }
            out[i*n+j]=out[j*n+i]=float(sqrt(acc));
        }
    }
}
extern "C" void top3(const float *d,int R,int N,const uint8_t *dirty,
                      const uint8_t *keep,float *out) {
    for(int j=0;j<N;j++){
        const float* row=d+size_t(j)*R;
        int ids[3]={-1,-1,-1};
        float raw[3]={INFINITY,INFINITY,INFINITY};
        float kept[3]={INFINITY,INFINITY,INFINITY};
        for(int i=0;i<R;i++){
           float x=row[i];
           if(x<raw[2]){
               int t=2;
               while(t>0 && x<raw[t-1]){raw[t]=raw[t-1]; ids[t]=ids[t-1];--t;}
               raw[t]=x;ids[t]=i;
           }
           if(keep[i] && x<kept[2]){
               int t=2;
               while(t>0 && x<kept[t-1]){kept[t]=kept[t-1];--t;}
               kept[t]=x;
           }
        }
        out[3*j]=(raw[0]+raw[1]+raw[2])/3;
        out[3*j+1]=(kept[0]+kept[1]+kept[2])/3;
        out[3*j+2]=float(dirty[ids[0]]+dirty[ids[1]]+dirty[ids[2]])/3;
    }
}
"""

def top3(d,dirty,keep):
    arr=np.ascontiguousarray(d.T)
    assert arr.dtype==np.float32 and arr.shape[1]==len(dirty)==len(keep)
    assert dirty.dtype==keep.dtype==np.bool_ and keep.sum()>=3
    assert np.isfinite(arr).all()
    flags=np.ascontiguousarray(dirty)
    retain=np.ascontiguousarray(keep)
    out=np.empty((len(arr),3),np.float32)
    lib.top3(arr.ctypes.data,len(flags),len(arr),flags.ctypes.data,retain.ctypes.data,out.ctypes.data)
    return out

def init():
    global lib
    with TemporaryDirectory() as tmp:
        so = str(Path(tmp)/'distance.so')
        subprocess.run(['g++','-O3','-std=c++17','-march=native','-fopenmp-simd',
                        '-fno-math-errno','-ffp-contract=off',
                        *(['-mprefer-vector-width=512'] if platform.machine() == 'x86_64' else []),
                        '-shared','-fPIC','-x','c++','-','-o',so],
                       check=True,input=SRC,text=True)
        lib=ctypes.CDLL(so)
    p,i=ctypes.c_void_p,ctypes.c_int
    lib.slide.argtypes=[p,i,i,p,i,p,p]
    lib.slide.restype=None
    lib.within.argtypes=[p,i,i,p]
    lib.within.restype=None
    lib.top3.argtypes=[p,i,i,p,p,p]
    lib.top3.restype=None


def slide(x,ids,y):
    assert x.shape[1]==y.shape[1] and len(x)>=96 and len(y)>=96
    assert x.flags.c_contiguous and x.dtype==np.float32
    assert (ids>=0).all() and (ids<=len(x)-96).all() and np.all(np.diff(ids)>0)
    yp=np.ascontiguousarray(np.pad(y.T,((0,0),(64,64))),dtype=np.float32)
    rows=np.full(len(x),-1,np.int32)
    rows[ids]=np.arange(len(ids))
    d=np.empty((len(ids),len(y)-95),np.float32)
    lib.slide(x.ctypes.data,len(x),x.shape[1],yp.ctypes.data,len(y),rows.ctypes.data,d.ctypes.data)
    return d


def within(x):
    assert x.flags.c_contiguous and x.dtype==np.float32
    d=np.empty((len(x),len(x)),np.float32)
    lib.within(x.ctypes.data,*x.shape,d.ctypes.data)
    return d


def check():
    from scipy.spatial.distance import cdist
    rng=np.random.default_rng(211)
    for H,Q,C in [(96,96,1),(96,250,3),(132,103,5),(192,288,1),(500,301,4),(151,500,31),(2048,257,2)]:
        x,y=[rng.normal(size=(length,C)).astype('f') for length in (H,Q)]
        x[0,0]=1e12
        ids=np.arange(0,H-95,2)
        a,b=[np.lib.stride_tricks.sliding_window_view(z,96,axis=0).reshape(len(z)-95,-1) for z in (x,y)]
        a=np.ascontiguousarray(a[ids])
        np.testing.assert_allclose(slide(x,ids,y),cdist(a,b),rtol=1e-6)
        np.testing.assert_allclose(within(a[:100]),cdist(a[:100],a[:100]),rtol=1e-6)

    # Exercise tied raw distances and independently masked neighbors.
    for ties in (False, True):
        d = rng.uniform(size=(310, 41)).astype(np.float32)
        if ties:
            d = np.round(d, 1)
        dirty = rng.random(len(d)) < 0.25
        keep = rng.random(len(d)) < 0.84
        ids = np.argsort(d, axis=0, kind='stable')[:3]
        raw = np.take_along_axis(d, ids, axis=0).mean(axis=0)
        pruned = np.sort(d[keep], axis=0)[:3].mean(axis=0)
        expected = np.stack([raw, pruned, dirty[ids].mean(axis=0)], axis=1)
        np.testing.assert_allclose(top3(d,dirty,keep),expected,rtol=1e-6)


if __name__=='__main__':
    init()
    check()
    print("Direct CPU distance validation passed.")
