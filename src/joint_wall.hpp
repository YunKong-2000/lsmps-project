#pragma once
#include "pressure_wall.hpp"

namespace ls {
// Construct h*D - sum(beta * u*_wall.n) directly, in velocity units.
// beta and ell are the actual wall and fluid entries in the Laplacian.
// The eliminated predictor trace still enters the pressure gradient.
struct JointSource {
    double net=0;
    bool fallback=false;
};
LS_HD inline JointSource joint_source(Stencil st,int i,const double* L,const double* u,
                                     const double* v,WallDivergence scheme){
    auto q=st.q;
    double Jx[2]{},Jy[2]{};
    bool affine=scheme==WallDivergence::Affine;
    if(affine){
        // J = h grad u, centered on i and estimated from fluid data only.
        Fit<2> f{};
        for(int k=st.off[i];k<st.off[i+1];++k){
            int j=st.idx[k];
            if(j>=q.fluid||st.detached(j))continue;
            double r[2]={(q.x[j]-q.x[i])/st.h,(q.y[j]-q.y[i])/st.h};
            double w=norm_weight(hypot(r[0],r[1]),st.expanded);
            f.add(r,w);
            for(int a=0;a<2;++a){
                Jx[a]+=w*r[a]*(u[j]-u[i]);
                Jy[a]+=w*r[a]*(v[j]-v[i]);
            }
        }
        affine=f.factor();
        if(affine){f.solve(Jx);f.solve(Jy);}
    }
    double net=affine?Jx[0]+Jy[1]:0.;
    for(int k=st.off[i];k<st.off[i+1];++k){
        int j=st.idx[k];
        if(L[k]==0)continue;
        double x=(q.x[j]-q.x[i])/st.h,y=(q.y[j]-q.y[i])/st.h;
        if(!affine){
            if(j<q.fluid)net+=.5*L[k]*(x*(u[j]+u[i])+y*(v[j]+v[i]));
            continue;
        }
        double a=u[i]+Jx[0]*x+Jx[1]*y,b=v[i]+Jy[0]*x+Jy[1]*y;
        if(j<q.fluid)net+=.5*L[k]*(x*(u[j]-a)+y*(v[j]-b));
        else{
            auto wall=st.wall[j-q.fluid];
            net-=L[k]*(wall.nx*a+wall.ny*b);
        }
    }
    return {net,scheme==WallDivergence::Affine&&!affine};
}
}
