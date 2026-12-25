#pragma once
#include "dynamic.hpp"

namespace ls {
// The pressure fit can use a different solid support from the divergence
// without changing the detector, D, wall traces or the velocity projection.
LS_HD inline bool has_solid(Stencil st,int i){
    for(int k=st.off[i];k<st.off[i+1];++k){
        int j=st.idx[k];
        if(j>=st.q.fluid&&st.wall[j-st.q.fluid].kind==0)return true;
    }
    return false;
}

// Fit only the two first derivatives and the isotropic curvature.
// The last column is x*x+y*y for a value difference and 2 n.r for
// a Neumann equation. The scaled Laplacian of that last basis is 4.
LS_HD inline bool radial_pressure(Stencil st,int i,double radius,double* wx,double* wy,double* L){
    Fit<3> f{};
    for(int k=st.off[i];k<st.off[i+1];++k){
        double B[5];
        double w=st.observation(i,st.idx[k],radius,true,B);
        if(w<=0)continue;
        B[2]+=B[4];
        f.add(B,w);
    }
    if(!f.factor())return false;
    double g[3]={1,0,0},v[3]={0,1,0},l[3]={0,0,4},check[3][3]{};
    f.solve(g);f.solve(v);f.solve(l);
    for(int k=st.off[i];k<st.off[i+1];++k){
        double B[5],w=st.observation(i,st.idx[k],radius,true,B);
        wx[k]=wy[k]=L[k]=0;
        if(w<=0)continue;
        B[2]+=B[4];
        for(int j=0;j<3;++j){
            wx[k]+=w*g[j]*B[j];wy[k]+=w*v[j]*B[j];L[k]+=w*l[j]*B[j];
        }
        for(int j=0;j<3;++j){
            check[0][j]+=wx[k]*B[j];check[1][j]+=wy[k]*B[j];check[2][j]+=L[k]*B[j];
        }
    }
    for(int j=0;j<3;++j)
        if(!(fabs(check[0][j]-(j==0))<=1.e-8 && fabs(check[1][j]-(j==1))<=1.e-8 &&
             fabs(check[2][j]-4*(j==2))<=1.e-8))return false;
    return true;
}

// Only called after the original free-surface and divergence decisions.
// Return 0 (full), 3 (original graph), 4 (radial), or -1 on failure.
LS_HD inline int wall_pressure_row(Stencil st,int i,Settings z,bool rescue,
                                  double* wx,double* wy,double* L){
    if(z.geometricPressure){
        st.wet=nullptr;
        for(int pass=0;pass<2;++pass){
            double radius=pass?st.expanded:st.base;
            if(!st.weights(i,radius,wx,wy,L))continue;
            auto q=quality(st,i,radius,wx,wy,L);
            if(q.diagonal>1.e-12 && q.bias<=z.bias &&
               (pass?q.ratio>=z.ratio:q.ratio>z.ratio))return 0;
        }
        rescue=true;
    }
    if(!rescue)return 0;
    if(z.radialPressure){
        for(int pass=0;pass<2;++pass){
            double radius=pass?st.expanded:st.base;
            if(!radial_pressure(st,i,radius,wx,wy,L))continue;
            auto q=quality(st,i,radius,wx,wy,L);
            if(q.diagonal>1.e-12&&q.ratio>=z.ratio)return 4;
        }
    }
    return rescue_row(st,i,wx,wy,L)?3:-1;
}
}
