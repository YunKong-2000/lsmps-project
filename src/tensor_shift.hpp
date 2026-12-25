#pragma once
#include "fit.hpp"

namespace ls {
// Coordinates and energy are in units of h and h^2 respectively.
// Hessian of sum_j .5 * max(0, target - |r_ij|)^2, neighbors fixed.
// On a straight compressed line the force cancels, but a transverse
// displacement has negative curvature. Only the deviator selects a direction.
struct ContactTensor {
    double xx=0,xy=0,yy=0,overlap=0;

    LS_HD void add(double x,double y,double target=.98){
        double r=hypot(x,y);
        if(r>=target||r<1.e-10)return;
        double a=target/r;
        x/=r;y/=r;
        xx+=a*x*x;xy+=a*x*y;yy+=a*y*y;
        overlap+=a-1.;
    }

    // Project the wall's inward normal onto the soft eigenspace.
    // No arbitrary sign convention for the eigenvector is required.
    LS_HD double release(double nx,double ny,double& dx,double& dy) const {
        dx=dy=0.;
        double gap=hypot(xx-yy,2*xy);
        double k=overlap-.5*(xx+yy-gap);
        if(gap<=1.e-12||k<=0)return 0.;
        double a=(xx-yy)/gap,b=2*xy/gap;
        double x=.5*((1-a)*nx-b*ny),y=.5*((1+a)*ny-b*nx);
        if(nx*x+ny*y<.5)return 0.;
        dx=x;dy=y;
        return fmin(1.,k);
    }
};

struct Release {double x=0,y=0,score=0;};

LS_HD inline Release wall_release(Stencil st,int i,Settings z){
    const auto q=st.q;
    double h=st.h,x=q.x[i],y=q.y[i],nx=0,ny=0;
    // Use one straight face only. Endpoints and two-wall corners have
    // different feasible cones. Leave the existing corner rule in place.
    if(z.openTank&&y<=z.height&&fmin(x,z.width-x)<1.5*h)
        nx=x<.5*z.width?1.:-1.;
    if((z.openTank||z.channel)&&y<1.5*h)ny=1.;
    if(z.channel&&z.height-y<1.5*h)ny=-1.;
    if((nx!=0)==(ny!=0))return {};
    ContactTensor T{};
    bool above=false,below=false;
    for(int k=st.off[i];k<st.off[i+1];++k){
        int j=st.idx[k];if(j>=q.fluid||st.detached(j))continue;
        double a=(x-q.x[j])/h,b=(y-q.y[j])/h;
        if(a*a+b*b>=.98*.98)continue;
        T.add(a,b);
        double t=nx*b-ny*a;
        above|=t>0.;below|=t<0.;
    }
    if(!above||!below)return {};
    Release r{};
    double score=T.release(nx,ny,r.x,r.y);
    r.score=score*(nx*r.x+ny*r.y);
    r.x*=score;r.y*=score;
    return r;
}

// A compressed chain should not move as a single row. Select disjoint
// release sites on the local contact graph using the same frozen geometry.
LS_HD inline bool selected(Stencil st,int i,const Release* proposals){
    if(!proposals||proposals[i].score<=0)return false;
    for(int k=st.off[i];k<st.off[i+1];++k){
        int j=st.idx[k];if(j>=st.q.fluid)continue;
        double x=st.q.x[j]-st.q.x[i],y=st.q.y[j]-st.q.y[i];
        if(x*x+y*y>=.98*.98*st.h*st.h)continue;
        if(proposals[j].score>proposals[i].score||
           (proposals[j].score==proposals[i].score&&j<i))return false;
    }
    return true;
}

// Each wet solid sample reserves its closest visible continuum neighbor.
// Retaining that witness is sufficient even if other shifts are rejected.
inline void wall_witnesses(Stencil st,int* witness){
    int n=st.q.fluid;
    each(st.q.total-n,LS_FOR(int b){
        int i=b+n,owner=-1;
        double best=1.15*1.15*st.h*st.h;
        if(st.wall[b].kind==0)for(int k=st.off[i];k<st.off[i+1];++k){
            int j=st.idx[k];
            if(j>=n||st.detached(j))continue;
            double x=st.q.x[i]-st.q.x[j],y=st.q.y[i]-st.q.y[j];
            double d=x*x+y*y;
            if(d<best||(d==best&&j<owner)){best=d;owner=j;}
        }
        witness[b]=owner;
    });
}
LS_HD inline bool retains_coverage(Stencil st,int i,const int* witness,double dx,double dy){
    for(int k=st.off[i];k<st.off[i+1];++k){
        int j=st.idx[k];
        if(j<st.q.fluid||witness[j-st.q.fluid]!=i)continue;
        double x=st.q.x[i]-st.q.x[j],y=st.q.y[i]-st.q.y[j];
        double bound=fmax(x*x+y*y,1.02*1.02*st.h*st.h);
        if((x+dx)*(x+dx)+(y+dy)*(y+dy)>bound)return false;
    }
    return true;
}

// Orthogonal projection onto n.delta <= max(0,d-h/2), n pointing
// out of the fluid. Unilateral clearance, not a prescribed layer position.
// The order is immaterial for the existing orthogonal planar faces.
LS_HD inline void project_clearance(Stencil st,int i,double& dx,double& dy){
    for(int k=st.off[i];k<st.off[i+1];++k){
        int j=st.idx[k];if(j<st.q.fluid)continue;
        Wall w=st.wall[j-st.q.fluid];if(w.kind!=0)continue;
        double a=w.x-st.q.x[i],b=w.y-st.q.y[i];
        if(a*a+b*b>st.h*st.h)continue;
        double d=a*w.nx+b*w.ny;
        if(d<0.)continue;
        double excess=fmax(0.,w.nx*dx+w.ny*dy-fmax(0.,d-.5*st.h));
        dx-=excess*w.nx;dy-=excess*w.ny;
    }
}

LS_HD inline void project_wall_shift(double& dx,double& dy,double x,double y,
                                      bool wx,bool wy,Settings z){
    if(wx)dx=!z.unilateral?0.:(x<z.width*.5?fmax(0.,dx):fmin(0.,dx));
    if(wy)dy=!z.unilateral?0.:(z.channel&&y>z.height*.5?fmin(0.,dy):fmax(0.,dy));
}
}
