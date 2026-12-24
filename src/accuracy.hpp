#pragma once
#include "engine.hpp"
#include <iostream>

namespace ls {
// Manufactured pressure on the unit square. Keep the production Neumann
// source (bed flux +1 and zero side flux). Add the volume source separately.
// Two calls distinguish gradient truncation from error in the solved pressure.
struct Manufactured final : LinearSolver {
    int n;
    double h,lapError=0;
    bool inject=true;
    const Cloud& f;
    double offset;
    Native solver;
    Manufactured(int size,const Case& c):n(size),h(1./size),f(c.cloud),offset(-c.gy*c.dt*c.dt){}
    Report solve(CsrView A,const double* wall,double* pressure,Control ctl) override {
        if(A.n!=n*(n-1))throw Error(6,"unexpected MMS boundary mask");
        D exact(A.n),right(A.n),delta(A.n),reference(A.n),X(f.x),Y(f.y);
        auto p=exact.p,b=right.p,e=delta.p,t=reference.p,x=X.p,y=Y.p;
        double h2=h*h,dy=offset;
        each(A.n,LS_FOR(int i){
            constexpr double pi=3.14159265358979323846;
            const double yp=y[i]-dy;
            const double a=.15*cos(pi*x[i])*cos(.5*pi*yp);
            p[i]=1-yp+a;
            t[i]=1.25*pi*pi*a;
            b[i]=wall[i]+h2*t[i];
        });
        if(inject){
            each(A.n,LS_FOR(int i){
                double ap=0;
                for(int k=A.ptr[i];k<A.ptr[i+1];++k)ap+=A.val[k]*p[A.col[k]];
                e[i]=(ap-b[i])/h2;
                pressure[i]=p[i];
            });
            double num=0,den=0;
            for(double v:delta.host())num+=v*v;
            for(double v:reference.host())den+=v*v;
            lapError=std::sqrt(num/den);
            return {};
        }
        return solver.solve(A,b,pressure,ctl);
    }
};

inline double mms_gradient(const Result& r,double dt){
    constexpr double pi=3.14159265358979323846;
    double num=0,den=0;
    for(size_t i=0;i<r.xp.size();++i){
        double x=r.xp[i],y=r.yp[i];
        double dx=-.15*pi*std::sin(pi*x)*std::cos(.5*pi*y);
        double dy=-1-.075*pi*std::cos(pi*x)*std::sin(.5*pi*y);
        double a=(r.up[i]-r.u[i])/dt-dx,b=(r.vp[i]-r.v[i])/dt-dy;
        num+=a*a+b*b;den+=dx*dx+dy*dy;
    }
    return std::sqrt(num/den);
}
void accuracy(const std::string& directory){
    std::cout<<std::setprecision(12)
             <<"n,jitter,gradient_l2,laplacian_l2,pressure_l2,solved_gradient_l2,residual,iterations\n";
    for(double jitter:{0.,.12}){
        double lastP=1,lastL=1,lastG=1;
        for(int n:{16,32,64,128}){
            Case c=load_case(directory,"hydrostatic",1./n,0);
            c.dt=.01;c.gy=-1;c.scale=c.rho=1;
            c.control.rtol=1.e-11;c.control.atol=1.e-14;
            auto& f=c.cloud;
            if(f.x.size()!=size_t(n*n))throw Error(2,"MMS requires the 1m x 1m hydrostatic case");
            for(int i=0;i<n*n;++i){
                f.x[i]+=jitter*c.h*std::sin(75.563*i+.53);
                f.y[i]=(f.surface[i]?1.:f.y[i]+jitter*c.h*std::cos(64.32*i+1.7))+c.dt*c.dt;
            }
            f.walls.erase(std::remove_if(f.walls.begin(),f.walls.end(),
                [](Wall w){return w.y>1;}),f.walls.end());
            Manufactured m(n,c);
            auto exact=project(c,false,&m);
            m.inject=false;
            auto solved=project(c,false,&m);
            double num=0,den=0;
            for(int i=0;i<n*n;++i){
                double d=solved.pressure[i]-exact.pressure[i];
                num+=d*d;den+=exact.pressure[i]*exact.pressure[i];
            }
            double pressure=std::sqrt(num/den),gradient=mms_gradient(exact,c.dt);
            std::cout<<n<<','<<jitter<<','<<gradient<<','<<m.lapError<<','<<pressure<<','
                     <<mms_gradient(solved,c.dt)<<','<<solved.report.residual<<','<<solved.report.iterations<<'\n';
            if(!(pressure<lastP && m.lapError<lastL && gradient<lastG &&
                solved.report.residual<=solved.report.tolerance))
                throw Error(6,"MMS failed spatial refinement or residual check");
            lastP=pressure;lastL=m.lapError;lastG=gradient;
        }
    }
}
}
