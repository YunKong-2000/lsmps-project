#pragma once
#include "compatible.hpp"

namespace ls {
// Uniform fluid mass. Solve C C^T z = C u* from zero by CG, then project
// u = u* - C^T z. The divergence part of C is h D, the wall part is
// the linear normal trace. Surface pressure rows are omitted (z=0 there).
// Finite budgets are diagnostic: record the actual constraint residual.
inline Report adjoint_pressure(Constraints C,int limit,const double* u,const double* v,
                               double* U,double* V,double* pressure,double rho,double dt,double& lineScale,
                               SolverContext& ctx){
    int n=C.st.q.fluid,m=C.st.q.total;
    D R(m),Z(m),P(m),Q(m),X(m),Y(m);
    auto r=R.p,z=Z.p,p=P.p,q=Q.p,x=X.p,y=Y.p;
    each(n,LS_FOR(int i){x[i]=u[i];y[i]=v[i];});
    C.apply(x,y,r);
    each(m,LS_FOR(int i){z[i]=0;p[i]=r[i];});
    Report info;
    double rr=dot_constraint(m,r,r,ctx);
    info.initial=std::sqrt(rr);
    info.tolerance=std::max(1.e-8*info.initial,1.e-13*std::sqrt(double(n)));
    while(info.iterations<limit&&rr>info.tolerance*info.tolerance){
        C.adjoint(p,x,y);
        C.apply(x,y,q);
        double den=dot_constraint(m,p,q,ctx);
        if(!(den>0&&std::isfinite(den)))throw Error(5,"adjoint CG breakdown");
        double alpha=rr/den;
        each(m,LS_FOR(int i){z[i]+=alpha*p[i];r[i]-=alpha*q[i];});
        double next=dot_constraint(m,r,r,ctx);
        double beta=next/rr;
        each(m,LS_FOR(int i){p[i]=r[i]+beta*p[i];});
        rr=next;
        ++info.iterations;
    }
    C.adjoint(z,x,y);
    // Finite precision can lose CG conjugacy before the budget is
    // exhausted. Minimize kinetic energy once along the computed ray,
    // scaling the multiplier and the correction by the SAME scalar.
    double norm=dot_constraint(n,x,x,ctx)+dot_constraint(n,y,y,ctx);
    double work=dot_constraint(n,x,u,ctx)+dot_constraint(n,y,v,ctx);
    double theta=norm>0.?work/norm:1.;
    if(!(theta>0&&std::isfinite(theta)))throw Error(5,"invalid adjoint search direction");
    lineScale=theta;
    double scale=-rho*C.st.h/dt;
    each(n,LS_FOR(int i){
        U[i]=u[i]-theta*x[i];V[i]=v[i]-theta*y[i];
        pressure[i]=scale*theta*z[i];
    });
    C.apply(U,V,r);
    info.residual=std::sqrt(dot_constraint(m,r,r,ctx));
    if(!std::isfinite(info.residual))throw Error(5,"nonfinite adjoint residual");
    return info;
}
}
