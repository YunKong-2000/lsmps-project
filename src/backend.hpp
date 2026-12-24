#pragma once
#include "model.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <sstream>
#include <utility>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <cub/cub.cuh>
#define LS_HD __host__ __device__
#define LS_FOR [=] __device__
#define CUDA_CALL(expr) ls::check(int(expr),#expr,__LINE__)
#else
#define LS_HD
#define LS_FOR [=]
#endif

namespace ls {
#ifdef __CUDACC__
inline void check(int status,const char* call,int line){
    if(status) throw Error(3,std::string(call)+" failed at line "+std::to_string(line)+
                          ", library status "+std::to_string(status));
}
template<class F> __global__ void each_kernel(int n,F f){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) f(i);
}
#endif
template<class F> void each(int n,F f){
    if(n<=0) return;
#ifdef __CUDACC__
    each_kernel<<<1+(n-1)/128,128>>>(n,f);
    CUDA_CALL(cudaGetLastError());
#else
    for(int i=0;i<n;++i) f(i);
#endif
}
template<class T> struct Buffer {
    T* p=nullptr;
    size_t n;
    explicit Buffer(size_t count=0):n(count){
        if(!n) return;
#ifdef __CUDACC__
        CUDA_CALL(cudaMalloc(&p,n*sizeof(T)));
#else
        p=new T[n];
#endif
    }
    explicit Buffer(const std::vector<T>& v):Buffer(v.size()){
        if(!n) return;
#ifdef __CUDACC__
        CUDA_CALL(cudaMemcpy(p,v.data(),n*sizeof(T),cudaMemcpyHostToDevice));
#else
        std::copy(v.begin(),v.end(),p);
#endif
    }
    Buffer(Buffer const&)=delete;
    Buffer& operator=(Buffer const&)=delete;
    Buffer(Buffer&& b) noexcept:p(b.p),n(b.n){ b.p=nullptr; b.n=0; }
    ~Buffer(){
#ifdef __CUDACC__
        if(p) cudaFree(p);
#else
        delete[] p;
#endif
    }
    std::vector<T> host() const {
        std::vector<T> v(n);
        if(!n) return v;
#ifdef __CUDACC__
        CUDA_CALL(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
#else
        std::copy_n(p,n,v.data());
#endif
        return v;
    }
    T at(size_t i) const {
        T value;
        if(i>=n) throw Error(4,"index out of bounds");
#ifdef __CUDACC__
        CUDA_CALL(cudaMemcpy(&value,p+i,sizeof(T),cudaMemcpyDeviceToHost));
#else
        value=p[i];
#endif
        return value;
    }
};
using D=Buffer<double>;
using I=Buffer<int>;
using Bytes=Buffer<unsigned char>;

inline int offsets(const I& counts,I& ptr){
    // Sum in 64 bits before narrowing to the FP64/int32 CSR ABI.
    int n=int(counts.n);
    Buffer<long long> input(n+1),out(n+1);
    auto c=counts.p; auto a=input.p; auto b=out.p;
    each(n+1,LS_FOR(int i){a[i]=i<n?c[i]:0;});
#ifdef __CUDACC__
    size_t bytes=0;
    CUDA_CALL(cub::DeviceScan::ExclusiveSum(nullptr,bytes,a,b,n+1));
    Bytes work(bytes);
    CUDA_CALL(cub::DeviceScan::ExclusiveSum(work.p,bytes,a,b,n+1));
#else
    std::exclusive_scan(a,a+n+1,b,0LL);
#endif
    auto total=out.at(n);
    if(total<0 || total>std::numeric_limits<int>::max()) throw Error(4,"CSR exceeds int32");
    auto dst=ptr.p;
    each(n+1,LS_FOR(int i){dst[i]=int(b[i]);});
    return int(total);
}

inline void sort_pairs(I& keys,I& sorted,I& index){
    int n=int(keys.n);
    I original(n);
    auto src=original.p;
    each(n,LS_FOR(int i){src[i]=i;});
#ifdef __CUDACC__
    size_t bytes=0;
    CUDA_CALL(cub::DeviceRadixSort::SortPairs(nullptr,bytes,keys.p,sorted.p,src,index.p,n));
    Bytes work(bytes);
    CUDA_CALL(cub::DeviceRadixSort::SortPairs(work.p,bytes,keys.p,sorted.p,src,index.p,n));
#else
    std::stable_sort(src,src+n,[&](int i,int j){return keys.p[i]<keys.p[j];});
    for(int i=0;i<n;++i){index.p[i]=src[i];sorted.p[i]=keys.p[src[i]];}
#endif
}
}
