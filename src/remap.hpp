#pragma once
#include "backend.hpp"

namespace ls {
// FP64 binary reduction. Keep the pairing identical on CPU and GPU; only
// the small global moment vectors are read back before the update.
struct Moments {
    double a[7];
    LS_HD Moments operator+(const Moments& b) const{
        Moments r{};
        for(int k=0;k<7;++k)r.a[k]=a[k]+b.a[k];
        return r;
    }
};
inline Moments combine(Buffer<Moments>& block,int n){
    auto p=block.p;
    while(n>1){
        int mid=n/2+n%2;
        each(n-mid,LS_FOR(int i){p[i]=p[i]+p[i+mid];});
        n=mid;
    }
    return block.at(0);
}
struct RemapData {
    int n;
    const double *x,*y,*u,*v,*area;
    double *X,*Y,*U,*V;
    LS_HD bool moved(int i) const {return x[i]!=X[i]||y[i]!=Y[i];}
};

// Projection of the Taylor estimate in the mass inner product, restricted
// to particles with an accepted displacement. rho is constant and cancels.
// Reject the entire artificial displacement if the moment constraints are
// incompatible. This never rolls back physical advection or wall contact.
inline bool remap_velocity(RemapData q,Remap mode,double gx,double gy){
    if(mode==Remap::Taylor)return true;
    if(mode==Remap::None){
        each(q.n,LS_FOR(int i){q.U[i]=q.u[i];q.V[i]=q.v[i];});
        return true;
    }
    Buffer<Moments> block(q.n);
    auto b=block.p;
    each(q.n,LS_FOR(int i){
        double m=q.moved(i)?q.area[i]:0.;
        b[i]=Moments{{m,m*q.X[i],m*q.Y[i],m*q.u[i],m*q.v[i],
                      m*(q.U[i]-q.u[i]),m*(q.V[i]-q.v[i])}};
    });
    const auto avg=combine(block,q.n);
    double mass=avg.a[0];
    if(mass==0.)return true;
    double cx=avg.a[1]/mass,cy=avg.a[2]/mass;
    double u=avg.a[3]/mass,v=avg.a[4]/mass;
    double du=avg.a[5]/mass,dv=avg.a[6]/mass;
    if(mode==Remap::Momentum){
        each(q.n,LS_FOR(int i){
            if(q.moved(i)){q.U[i]-=du;q.V[i]-=dv;}
        });
        return true;
    }
    each(q.n,LS_FOR(int i){
        double m=q.moved(i)?q.area[i]:0.;
        double x=q.X[i]-cx,y=q.Y[i]-cy,dx=q.X[i]-q.x[i],dy=q.Y[i]-q.y[i];
        double a=q.u[i]-u,c=q.v[i]-v,A=q.U[i]-du-u,C=q.V[i]-dv-v;
        b[i]=Moments{{m*(x*x+y*y),m*(x*c-y*a-dx*q.v[i]+dy*q.u[i]),
                      m*(x*C-y*A),m*(a*a+c*c),m*(A*A+C*C),
                      m*(gx*dx+gy*dy),0.}};
    });
    auto s=combine(block,q.n);
    double I=s.a[0],L=s.a[1],Lt=s.a[2],K=s.a[3],Kt=s.a[4];
    if(!(I>1.e-26*mass))return false;
    double spin=L/I,spinT=Lt/I;
    double work=mode==Remap::Mechanical?2*s.a[5]:0.;
    double target=K+work-L*spin,available=Kt-Lt*spinT;
    // Near rest or a pure rigid motion there is no resolved fluctuation
    // to rescale. Do not generate velocities from a potential energy change.
    if(!(available>1.e-12*Kt && target>=0. && std::abs(work)<=.1*K))return false;
    double scale=std::sqrt(target/available);
    if(!(scale>=.5&&scale<=2.))return false;
    each(q.n,LS_FOR(int i){
        if(!q.moved(i))return;
        double x=q.X[i]-cx,y=q.Y[i]-cy;
        q.U[i]=u-spin*y+scale*(q.U[i]-du-u+spinT*y);
        q.V[i]=v+spin*x+scale*(q.V[i]-dv-v-spinT*x);
    });
    return true;
}
}
