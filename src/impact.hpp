#pragma once
#include "dynamic.hpp"

namespace ls {
// Optional central, pair-symmetric artificial viscosity, evaluated at x*.
// For equal particle masses, this stage alone conserves linear momentum
// and torque about the predicted coordinates. It is a numerical dissipation.
LS_HD inline double pair_weight(double dist,double relative,double dtOverH,double ref,double strength){
    double kernel=1-dist/1.8;
    return strength*dtOverH*(ref+4*fabs(relative))*kernel*kernel;
}
inline double dissipate(Stencil st,double* u,double* v,double strength,double dt,double ref,double rho){
    if(strength==0)return 0;
    auto q=st.q;
    int n=q.fluid;
    D degree(n),du(n),dv(n),change(n);
    auto sum=degree.p,a=du.p,b=dv.p,e=change.p;
    for(int pass=0;pass<2;++pass){
        each(n,LS_FOR(int i){
            double sx=0,sy=0,wSum=0;
            for(int k=st.off[i];k<st.off[i+1];++k){
                int j=st.idx[k];
                if(j>=n)continue;
                double dx=q.x[j]-q.x[i],dy=q.y[j]-q.y[i],r=hypot(dx,dy);
                if(r>=1.8*st.h || r<=1.e-10*st.h)continue;
                dx/=r;dy/=r;
                double jump=(u[j]-u[i])*dx+(v[j]-v[i])*dy;
                double weight=pair_weight(r/st.h,jump,dt/st.h,ref,strength);
                if(!pass){wSum+=weight;continue;}
                // Bound the sum of incident coefficients without breaking symmetry.
                weight*=.9/fmax(.9,fmax(sum[i],sum[j]));
                sx+=weight*jump*dx;sy+=weight*jump*dy;
            }
            if(!pass)sum[i]=wSum;
            else {a[i]=sx;b[i]=sy;}
        });
    }
    each(n,LS_FOR(int i){
        e[i]=u[i]*a[i]+v[i]*b[i]+.5*(a[i]*a[i]+b[i]*b[i]);
        u[i]+=a[i];v[i]+=b[i];
    });
    auto d=change.host();
    return rho*st.h*st.h*std::accumulate(d.begin(),d.end(),0.);
}

// Gradual number-density feedback in well-supported bulk liquid only.
// Use a separate field to avoid confusing it with the actual measured divergence.
inline void bulk_source(Stencil st,const int* mask,double* source,double strength,double ref){
    const auto q=st.q;
    double n0=0;
    const double radius=2.1;
    for(int x=-2;x<=2;++x)for(int y=-2;y<=2;++y)
        if(x||y)n0+=norm_weight(std::hypot(x,y),radius);
    each(q.fluid,LS_FOR(int i){
        source[i]=0;
        if(strength==0||mask[i])return;
        double density=0;
        for(int k=st.off[i];k<st.off[i+1];++k){
            int j=st.idx[k];
            double dist=hypot(q.x[j]-q.x[i],q.y[j]-q.y[i])/st.h;
            if(j>=q.fluid){if(dist<radius-.5)return;continue;}
            if(mask[j]&&dist<radius-.45)return;
            density+=norm_weight(dist,radius);
        }
        source[i]=strength*ref/st.h*(density/n0-1);
    });
}
}
