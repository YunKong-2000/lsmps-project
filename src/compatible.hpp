#pragma once
#include "fit.hpp"
#include "bicgstab.hpp"

namespace ls {
// Predictor geometry only. C stacks h*D and weighted wet-wall normal traces.
// First eliminate the velocity samples at walls by the linear extension E.
// Both C and C^T use exactly the same stored coefficients. Wall values are
// scratch, not independent velocity DOFs. No assembled two-hop matrix.
struct Constraints {
    Stencil st;
    const int* reverse;
    const double *ax,*ay,*cx,*cy;

    void apply(double* u,double* v,double* dst) const {
        Constraints a=*this;
        auto q=st.q;
        each(q.total-q.fluid,LS_FOR(int b){
            int i=q.fluid+b;
            double x=0,y=0;
            for(int k=a.st.off[i];k<a.st.off[i+1];++k){
                int j=a.st.idx[k];
                if(j>=q.fluid)continue;
                x+=a.ax[k]*u[j];y+=a.ay[k]*v[j];
            }
            u[i]=x;v[i]=y;
            dst[i]=a.cx[i]*x+a.cy[i]*y;
        });
        each(q.fluid,LS_FOR(int i){
            double d=a.cx[i]*u[i]+a.cy[i]*v[i];
            for(int k=a.st.off[i];k<a.st.off[i+1];++k){
                int j=a.st.idx[k];
                d+=a.ax[k]*u[j]+a.ay[k]*v[j];
            }
            dst[i]=d;
        });
    }

    void adjoint(const double* p,double* u,double* v) const {
        Constraints a=*this;
        auto q=st.q;
        // Gather the divergence rows and the explicit normal constraints.
        each(q.total,LS_FOR(int i){
            double x=a.cx[i]*p[i],y=a.cy[i]*p[i];
            for(int k=a.st.off[i];k<a.st.off[i+1];++k){
                int j=a.st.idx[k];
                if(j>=q.fluid)continue;
                int r=a.reverse[k];
                x+=a.ax[r]*p[j];y+=a.ay[r]*p[j];
            }
            u[i]=x;v[i]=y;
        });
        // Pull wall contributions back through E^T.
        each(q.fluid,LS_FOR(int i){
            double x=u[i],y=v[i];
            for(int k=a.st.off[i];k<a.st.off[i+1];++k){
                int j=a.st.idx[k];
                if(j<q.fluid)continue;
                int r=a.reverse[k];
                x+=a.ax[r]*u[j];y+=a.ay[r]*v[j];
            }
            u[i]=x;v[i]=y;
        });
    }
};

struct ConstraintData {
    D ax,ay,cx,cy;
    I rev;
    int skipped=0;
    ConstraintData(Stencil st,int edges,const int* surface,const int* retry,double weight,bool freeRows):
        ax(edges),ay(edges),cx(st.q.total),cy(st.q.total),rev(edges){
        assemble(st,surface,retry,weight,freeRows);
    }
    // NVCC extended lambdas must be enclosed by an addressable function.
    void assemble(Stencil st,const int* surface,const int* retry,double weight,bool freeRows){
        int n=st.q.fluid,nt=st.q.total;
        auto x=ax.p,y=ay.p,dx=cx.p,dy=cy.p;
        auto revIndex=rev.p;
        I status(nt);
        auto flag=status.p;
        each(nt,LS_FOR(int i){
            dx[i]=dy[i]=0.;flag[i]=0;
            for(int k=st.off[i];k<st.off[i+1];++k){
                x[k]=y[k]=0.;
                int j=st.idx[k],r=st.off[j];
                while(r<st.off[j+1]&&st.idx[r]!=i)++r;
                if(r==st.off[j+1]){flag[i]=-1;return;}
                revIndex[k]=r;
            }
            if(i<n){
                if(st.detached(i)||(surface[i]&&!freeRows))return;
                if(st.typeB(i)){
                    for(int k=st.off[i];k<st.off[i+1];++k){
                        x[k]=st.bx[k];y[k]=st.by[k];
                        dx[i]-=x[k];dy[i]-=y[k];
                    }
                    return;
                }
                double radius=retry[i]?st.expanded:st.base;
                Fit<5> f{};
                if(!st.factor(i,radius,false,f)){
                    flag[i]=surface[i]?1:-2;
                    return;
                }
                double a[5]={1},b[5]={0,1};
                f.solve(a);f.solve(b);
                for(int k=st.off[i];k<st.off[i+1];++k){
                    double B[5],w=st.observation(i,st.idx[k],radius,false,B);
                    if(w<=0)continue;
                    for(int l=0;l<5;++l){x[k]+=w*a[l]*B[l];y[k]+=w*b[l]*B[l];}
                    dx[i]-=x[k];dy[i]-=y[k];
                }
                return;
            }
            if(!st.wet[i-n])return;
            double rowScale=weight*sqrt(st.wall_factor(i));
            dx[i]=rowScale*st.wall[i-n].nx;
            dy[i]=rowScale*st.wall[i-n].ny;
            int closest=-1;double best=1.e300;
            for(int pass=0;pass<2;++pass){
                double R=pass?st.expanded:st.base;
                Fit<3> f{};
                for(int k=st.off[i];k<st.off[i+1];++k){
                    int j=st.idx[k];if(j>=n||st.detached(j))continue;
                    double a=(st.q.x[j]-st.q.x[i])/st.h,b=(st.q.y[j]-st.q.y[i])/st.h;
                    double B[3]={1,a,b};
                    double r=hypot(a,b);
                    if(r<best){best=r;closest=k;}
                    double t=1-r/R;
                    if(t>0)f.add(B,t*t);
                }
                if(!f.factor())continue;
                double z[3]={1};
                f.solve(z);
                for(int k=st.off[i];k<st.off[i+1];++k){
                    int j=st.idx[k];if(j>=n||st.detached(j))continue;
                    double a=(st.q.x[j]-st.q.x[i])/st.h,b=(st.q.y[j]-st.q.y[i])/st.h;
                    double t=1-hypot(a,b)/R;
                    if(t>0)x[k]=y[k]=(z[0]+a*z[1]+b*z[2])*(t*t);
                }
                return;
            }
            if(closest>=0)x[closest]=y[closest]=1.;
            else flag[i]=-3;
        });
        for(int v:status.host()){
            if(v<0)throw Error(4,"invalid adjacency or unsupported projection constraint");
            skipped+=v;
        }
    }
    Constraints view(Stencil st)const{return {st,rev.p,ax.p,ay.p,cx.p,cy.p};}
};

inline double dot_constraint(int n,const double* a,const double* b,SolverContext& ctx){
#ifdef __CUDACC__
    if(!ctx.blas.h)CUDA_CALL(cublasCreate(&ctx.blas.h));
    double d;
    CUDA_CALL(cublasDdot(ctx.blas.h,n,a,1,b,1,&d));
    return d;
#else
    (void)ctx;
    return std::inner_product(a,a+n,b,0.);
#endif
}

// Starting at zero, conjugate residual iterations approximate the minimum-norm velocity repair in
// range(C^T). The multiplier is an auxiliary variable, never a wall pressure.
inline void correct_defect(Constraints C,double* u,double* v,int limit,
                           SolverContext& ctx,ProjectionReport& info){
    int n=C.st.q.fluid,m=C.st.q.total;
    D dx(m),dy(m),dr(m),dp(m),dw(m),dz(m),ar(m);
    auto x=dx.p,y=dy.p,r=dr.p,p=dp.p,w=dw.p,z=dz.p,q=ar.p;
    C.apply(u,v,r);
    each(m,LS_FOR(int i){p[i]=w[i]=z[i]=0.;});
    double rr=dot_constraint(m,r,r,ctx);
    const double ref=rr;
    const double tol=std::max(1.e-26*n,1.e-12*ref);
    info.before=std::sqrt(ref/n)/C.st.h;
    double prev=1.;
    for(int k=0;k<limit&&rr>tol;++k){
        C.adjoint(r,x,y);
        C.apply(x,y,q);
        double num=dot_constraint(m,r,q,ctx);
        if(!(num>0.)||!std::isfinite(num))throw Error(5,"constraint normal product breakdown");
        double beta=k?num/prev:0.;
        each(m,LS_FOR(int i){p[i]=r[i]+beta*p[i];w[i]=q[i]+beta*w[i];});
        double denom=dot_constraint(m,w,w,ctx);
        if(!(denom>0.)||!std::isfinite(denom))throw Error(5,"constraint solve breakdown");
        double alpha=num/denom;
        each(m,LS_FOR(int i){z[i]+=alpha*p[i];r[i]-=alpha*w[i];});
        rr=dot_constraint(m,r,r,ctx);
        prev=num;
        ++info.iterations;
    }
    C.adjoint(z,x,y);
    each(n,LS_FOR(int i){
        u[i]-=x[i];v[i]-=y[i];
        p[i]=x[i]*x[i]+y[i]*y[i];
        w[i]=-u[i]*x[i]-v[i]*y[i]-.5*p[i];
    });
    C.apply(u,v,r);
    double rrTrue=dot_constraint(m,r,r,ctx);
    info.after=std::sqrt(rrTrue/n)/C.st.h;
    info.converged=rrTrue<=tol;
    auto norm=dp.host(),de=dw.host();
    for(int i=0;i<n;++i){
        info.maxChange=std::max(info.maxChange,std::sqrt(norm[i]));
        info.energy+=de[i];
    }
    if(!std::isfinite(rrTrue)||rrTrue>ref*1.00001+1e-25*n)
        throw Error(6,"constraint residual grew during correction");
    if(!std::isfinite(info.energy)||
       info.energy>1.e-10*(1.+std::accumulate(norm.begin(),norm.begin()+n,0.)))
        throw Error(6,"projection correction increased energy");
}
}
