#pragma once
#include "backend.hpp"

namespace ls {
#ifdef __CUDACC__
template<class T,auto Destroy> struct Handle {
    T h=nullptr;
    Handle()=default;
    Handle(const Handle&)=delete;
    ~Handle(){if(h) Destroy(h);}
};
#endif
// One context per evolving case. Rebind matrix descriptors each time
// because particle ordering and CSR structure can change between steps.
struct SolverContext {
#ifdef __CUDACC__
    Handle<cublasHandle_t,cublasDestroy> blas;
    Handle<cusparseHandle_t,cusparseDestroy> sp;
#endif
};
// Default stream, host scalars. Reuse the matrix descriptor and SpMV workspace
// throughout a solve. There is no CPU copy of A in the CUDA implementation.
class Algebra {
    CsrView A;
#ifdef __CUDACC__
    SolverContext& context;
    Handle<cusparseSpMatDescr_t,cusparseDestroySpMat> mat;
    Handle<cusparseDnVecDescr_t,cusparseDestroyDnVec> in,out;
    Handle<void*,cudaFree> scratch;
#endif
public:
    Algebra(CsrView a,double* x,double* y,SolverContext& ctx):A(a)
#ifdef __CUDACC__
        ,context(ctx)
#endif
    {
#ifdef __CUDACC__
        if(!context.blas.h)CUDA_CALL(cublasCreate(&context.blas.h));
        if(!context.sp.h)CUDA_CALL(cusparseCreate(&context.sp.h));
        CUDA_CALL(cusparseCreateCsr(&mat.h,a.n,a.n,a.nnz,const_cast<int*>(a.ptr),
            const_cast<int*>(a.col),const_cast<double*>(a.val),CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_32I,CUSPARSE_INDEX_BASE_ZERO,CUDA_R_64F));
        CUDA_CALL(cusparseCreateDnVec(&in.h,a.n,x,CUDA_R_64F));
        CUDA_CALL(cusparseCreateDnVec(&out.h,a.n,y,CUDA_R_64F));
        double one=1,zero=0;
        size_t bytes=0;
        CUDA_CALL(cusparseSpMV_bufferSize(context.sp.h,CUSPARSE_OPERATION_NON_TRANSPOSE,&one,
            mat.h,in.h,&zero,out.h,CUDA_R_64F,CUSPARSE_SPMV_CSR_ALG2,&bytes));
        if(bytes) CUDA_CALL(cudaMalloc(&scratch.h,bytes));
#else
        (void)x; (void)y; (void)ctx;
#endif
    }
    void mul(double* x,double* y){
#ifdef __CUDACC__
        CUDA_CALL(cusparseDnVecSetValues(in.h,x));
        CUDA_CALL(cusparseDnVecSetValues(out.h,y));
        double one=1,zero=0;
        CUDA_CALL(cusparseSpMV(context.sp.h,CUSPARSE_OPERATION_NON_TRANSPOSE,&one,
            mat.h,in.h,&zero,out.h,CUDA_R_64F,CUSPARSE_SPMV_CSR_ALG2,scratch.h));
#else
        for(int i=0;i<A.n;++i){
            double sum=0;
            for(int j=A.ptr[i];j<A.ptr[i+1];++j) sum+=A.val[j]*x[A.col[j]];
            y[i]=sum;
        }
#endif
    }
    double dot(const double* x,const double* y){
#ifdef __CUDACC__
        double r;
        CUDA_CALL(cublasDdot(context.blas.h,A.n,x,1,y,1,&r));
        return r;
#else
        return std::inner_product(x,x+A.n,y,0.);
#endif
    }
    double norm(const double* x){
#ifdef __CUDACC__
        double r;
        CUDA_CALL(cublasDnrm2(context.blas.h,A.n,x,1,&r));
#else
        double r=std::sqrt(dot(x,x));
#endif
        if(!std::isfinite(r)) throw Error(5,"non-finite Krylov norm");
        return r;
    }
};

struct Native final : LinearSolver {
    SolverContext context;
    Report solve(CsrView A,const double* b,double* x,Control ctl) override {
        int n=A.n;
        if(!n) return {};
        D dr(n),dh(n),dp(n),dv(n),ds(n),dt(n),dz(n),dw(n),dinv(n);
        auto r=dr.p, shadow=dh.p,p=dp.p,v=dv.p,s=ds.p,t=dt.p,z=dz.p,w=dw.p,inv=dinv.p;
        Algebra op(A,x,t,context);
        Report rep;
        rep.tolerance=std::max(ctl.rtol*op.norm(b),ctl.atol*std::sqrt(double(n)));
        I status(Ind{0});
        auto bad=status.p;
        each(n,LS_FOR(int i){
            double diag=0;
            for(int k=A.ptr[i];k<A.ptr[i+1];++k) if(A.col[k]==i) diag=A.val[k];
            if(!(diag>0 && diag<1.e300)){
#ifdef __CUDA_ARCH__
                atomicExch(bad,1);
#else
                *bad=1;
#endif
            } else inv[i]=1./diag;
        });
        if(status.at(0)) throw Error(5,"nonpositive or invalid Jacobi diagonal");
        auto verify=[&](){
            op.mul(x,t);
            each(n,LS_FOR(int i){r[i]=b[i]-t[i];});
            rep.residual=op.norm(r);
            return rep.residual<=rep.tolerance;
        };
        bool done=verify();
        rep.initial=rep.residual;
        if(done) return rep;
        double alpha=1,omega=1,prev=1,shadowNorm=0,rNorm=rep.initial;
        bool fresh=true;
        auto restart=[&](){
            if(verify()) return true;
            if(rep.restarts>=1) throw Error(5,"BiCGSTAB breakdown after restart");
            ++rep.restarts;
            fresh=true;
            rNorm=rep.residual;
            return false;
        };
        constexpr double eps=1.e-28;
        while(rep.iterations<ctl.limit){
            ++rep.iterations;
            if(fresh){
                each(n,LS_FOR(int i){shadow[i]=r[i];p[i]=r[i];});
                shadowNorm=rNorm;
            }
            double rho=op.dot(shadow,r);
            if(!std::isfinite(rho)||std::abs(rho)<=eps*shadowNorm*rNorm){
                if(restart()) return rep;
                continue;
            }
            if(!fresh){
                double beta=(rho/prev)*(alpha/omega);
                each(n,LS_FOR(int i){p[i]=r[i]+beta*(p[i]-omega*v[i]);});
            }
            fresh=false;
            each(n,LS_FOR(int i){z[i]=inv[i]*p[i];});
            op.mul(z,v);
            double den=op.dot(shadow,v);
            if(!std::isfinite(den)||std::abs(den)<=eps*shadowNorm*op.norm(v)){
                if(restart()) return rep;
                continue;
            }
            alpha=rho/den;
            each(n,LS_FOR(int i){s[i]=r[i]-alpha*v[i];w[i]=inv[i]*s[i];});
            double sn=op.norm(s);
            if(sn<=rep.tolerance){
                each(n,LS_FOR(int i){x[i]+=alpha*z[i];});
                if(restart()) return rep;
                continue;
            }
            op.mul(w,t);
            double tt=op.dot(t,t),ts=op.dot(t,s);
            if(!(tt>0)||!std::isfinite(tt)||!std::isfinite(ts)||std::abs(ts)<=eps*std::sqrt(tt)*sn){
                if(restart()) return rep;
                continue;
            }
            omega=ts/tt;
            each(n,LS_FOR(int i){x[i]+=alpha*z[i]+omega*w[i];r[i]=s[i]-omega*t[i];});
            prev=rho;
            rNorm=op.norm(r);
            if(rNorm<=rep.tolerance||rep.iterations%ctl.recheck==0){
                // Verify without changing the Krylov recurrence mid-cycle.
                op.mul(x,s);
                each(n,LS_FOR(int i){s[i]=b[i]-s[i];});
                rep.residual=op.norm(s);
                if(rep.residual<=rep.tolerance) return rep;
                if(rNorm<=rep.tolerance && restart()) return rep;
            }
        }
        if(verify()) return rep;
        throw Error(5,"BiCGSTAB reached iteration limit");
    }
};
}
