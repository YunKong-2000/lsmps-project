#pragma once
#include "fit.hpp"
#include "tensor_shift.hpp"
#include "bicgstab.hpp"

namespace ls {
// Frozen, post-advection state. Distances below are dimensional.
struct PairDemand {
    double x=0,y=0,extra=0;
    double nearest=1.e300,ex=0,ey=0,vt=0;

    LS_HD void add(double rx,double ry,double du,double dv,double h,double dt,double fraction){
        double d=hypot(rx,ry);
        if(d<1.e-10*h)return;
        double a=rx/d,b=ry/d;
        if(d<nearest){
            nearest=d; ex=a;ey=b; vt=-b*du+a*dv;
        }
        double closure=dt*fmax(0.,-a*du-b*dv);
        double risk=fmin(1.,fmax(0.,(.98*h-d+closure)/(.28*h)));
        double radial=.5*risk*closure;
        x+=radial*a;y+=radial*b;
        extra=fmax(extra,radial+.25*fraction*fmax(0.,.7*h-d));
    }
    LS_HD double limit(double h,double frac,double cap,double adaptive) const {
        return adaptive>0?fmin(adaptive*h*frac,fmax(cap*h*frac,extra)):cap*h*frac;
    }
};

// A slide must not consume radial separation already assigned to the
// closest pair. It only uses the remaining length budget. Aim towards
// the relative tangential velocity, then test the space to either side.
LS_HD inline bool add_slide(Stencil st,int i,PairDemand a,double dt,double limit,
                            bool surface,double nx,double ny,bool wx,bool wy,Settings z,
                            double& ax,double& ay){
    double h=st.h;
    if(a.nearest>=.7*h||fabs(a.vt)<1.e-10||limit<=0)return false;
    double length=hypot(ax,ay);
    if(length>=limit||ax*a.ex+ay*a.ey>.25*limit)return false;
    double amount=fmin(limit-length,.5*fmin(dt*fabs(a.vt),sqrt(fmax(0.,.49*h*h-a.nearest*a.nearest))));
    double tx=-a.ey*copysign(amount,a.vt),ty=a.ex*copysign(amount,a.vt);
    if(surface){
        double dn=nx*tx+ny*ty;
        tx-=dn*nx;ty-=dn*ny;
    }
    double x=st.q.x[i],y=st.q.y[i];
    if(!z.clearanceShift)project_wall_shift(tx,ty,x,y,wx,wy,z);
    if(tx*a.ex+ty*a.ey< -1.e-12*h||hypot(tx,ty)<1.e-10*h)return false;
    for(int k=st.off[i];k<st.off[i+1];++k){
        int j=st.idx[k];if(j>=st.q.fluid||st.detached(j))continue;
        double rx=x+ax-st.q.x[j],ry=y+ay-st.q.y[j];
        if(hypot(rx+tx,ry+ty)+1.e-12*h<fmin(.7*h,hypot(rx,ry)))return false;
    }
    ax+=tx;ay+=ty;
    return true;
}

// Eq. 48-52 auxiliary potential, discretized on a compact graph. Unknown
// is psi/h^2. No surface Dirichlet row and no entry in the physical PPE.
LS_HD inline double density_kernel(double d){
    double q=fmax(0.,1.-d/2.1);
    return q*q;
}
LS_HD inline double volume_source(double ratio,bool surface,bool sub){
    if(surface)return fmax(0.,1.-ratio/.9);
    return sub?fmax(0.,1.-ratio):1.-ratio;
}
inline Report volume_gradient(Stencil st,const int* fs,double gamma,double* dx,double* dy,
                              LinearSolver* solver){
    const int n=st.q.fluid;
    double n0=0,m2=0;
    for(int x=-2;x<=2;x++)for(int y=-2;y<=2;y++)if(x||y){
        double w=density_kernel(std::hypot(x,y));
        n0+=w;m2+=w*(x*x+y*y);
    }
    I counts(n),ptr(n+1);
    auto size=counts.p,off=ptr.p;
    each(n,LS_FOR(int i){
        int count=1;
        if(!st.detached(i))for(int k=st.off[i];k<st.off[i+1];++k){
            int j=st.idx[k];
            if(j<n&&!st.detached(j)&&hypot(st.q.x[i]-st.q.x[j],st.q.y[i]-st.q.y[j])/st.h<2.1)++count;
        }
        size[i]=count;
    });
    int nnz=offsets(counts,ptr);
    I col(nnz); D values(nnz),rhs(n),pot(n);
    auto jcol=col.p;auto val=values.p,b=rhs.p,p=pot.p;
    each(n,LS_FOR(int i){
        int row=off[i],next=row+1;
        jcol[row]=i;val[row]=1.;p[i]=b[i]=0.;
        if(st.detached(i))return;
        double diag=0,density=0;
        bool sub=false;
        for(int k=st.off[i];k<st.off[i+1];++k){
            int j=st.idx[k];if(st.detached(j))continue;
            double d=hypot(st.q.x[i]-st.q.x[j],st.q.y[i]-st.q.y[j])/st.h;
            if(d>=2.1)continue;
            double w=density_kernel(d);
            density+=w;
            if(j>=n)continue; // same density contribution, no flux through solid
            sub=sub||fs[j];
            double coeff=4.*w/m2;
            diag+=coeff;
            jcol[next]=j;val[next++]=-coeff;
        }
        if(diag>1.e-12){
            val[row]=diag/.9;
            b[i]=-gamma*volume_source(density/n0,fs[i],sub);
        }else for(int k=row+1;k<next;++k)val[k]=0;
    });
    Native fallback;
    Report report=(solver?solver:&fallback)->solve({n,nnz,off,jcol,val},b,p,{1.e-6,1.e-13,150,20});
    each(n,LS_FOR(int i){
        double gx=0,gy=0;
        for(int k=off[i]+1;k<off[i+1];++k){
            int j=jcol[k];
            double x=(st.q.x[j]-st.q.x[i])/st.h,y=(st.q.y[j]-st.q.y[i])/st.h;
            double w=-val[k]*m2*.25;
            double s=(p[j]-p[i])*w/fmax(x*x+y*y,1.e-12);
            gx+=s*x;gy+=s*y;
        }
        dx[i]=-2*st.h*gx/n0;dy[i]=-2*st.h*gy/n0;
    });
    return report;
}
struct ShiftObservation {
    int radial=0,raised=0,slide=0,close=0,veryClose=0,volume=0;
    double minAfter=1.e300;
};
}
