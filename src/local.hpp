#pragma once
#include "dynamic.hpp"
namespace ls {
// Flags in operator_mask: 1 Type B, 2 midpoint velocity coupling, 4 PPE
// constraint, 8 smooth, 16 Type B fallback, 32 rejected gradient, 64 skipped smoother.
struct VelocitySlope { double ux=0,uy=0,vx=0,vy=0; bool valid=false; };

// Type B has a fitted intercept. Differencing against the center is exact
// for derivative rows since a constant field belongs to the fit.
LS_HD inline bool type_b_row(Stencil st,int i,const int* surface,double rad,double* dx,double* dy){
    Fit<6> m{};
    bool nearSurface=false,nearWall=false;
    for(int k=st.off[i];k<st.off[i+1];++k){
        int j=st.idx[k];double B[6]={1};
        double w=st.observation(i,j,rad,false,B+1);
        if(w<=0)continue;
        m.add(B,w);
        if(j>=st.q.fluid)nearWall=true;
        else if(surface[j])nearSurface=true;
    }
    if(!nearSurface||nearWall)m.a[0][0]+=1;
    if(!m.factor())return false;
    double a[6]={0,1},b[6]={0,0,1};
    m.solve(a);m.solve(b);
    double gain=0;
    for(int k=st.off[i];k<st.off[i+1];++k){
        double B[6]={1},w=st.observation(i,st.idx[k],rad,false,B+1);
        double x=0,y=0;
        if(w>0)for(int l=0;l<6;++l){x+=a[l]*B[l]*w;y+=b[l]*B[l]*w;}
        dx[k]=x;dy[k]=y;gain+=hypot(x,y);
    }
    return gain<=5.;
}

// Velocity slopes times h, on the same predictor snapshot as the PPE.
LS_HD inline VelocitySlope slope(Stencil st,int i,double R,const double* u,const double* v){
    VelocitySlope g{};
    if(st.detached(i))return g;
    if(st.typeB(i)){
        for(int k=st.off[i];k<st.off[i+1];++k){
            int j=st.idx[k];
            g.ux+=st.bx[k]*(u[j]-u[i]);g.uy+=st.by[k]*(u[j]-u[i]);
            g.vx+=st.bx[k]*(v[j]-v[i]);g.vy+=st.by[k]*(v[j]-v[i]);
        }
        g.valid=true;return g;
    }
    Fit<5> m{};
    if(!st.factor(i,R,false,m))return g;
    double a[5]{},b[5]{};
    for(int k=st.off[i];k<st.off[i+1];++k){
        double B[5];int j=st.idx[k];
        double w=st.observation(i,j,R,false,B);
        if(w>0)for(int l=0;l<5;++l){
            a[l]+=w*B[l]*(u[j]-u[i]);b[l]+=w*B[l]*(v[j]-v[i]);
        }
    }
    m.solve(a);m.solve(b);
    return {a[0],a[1],b[0],b[1],true};
}

// For full Type-A rows, Sherman-Morrison reduces the DDC PPE to
// scale * (L p - rhs) = 0. Scale the entire row including wall flux.
LS_HD inline double ddc_scale(Stencil st,int i,double R){
    Fit<5> m{};double total=0;
    for(int k=st.off[i];k<st.off[i+1];++k){
        double B[5],w=st.observation(i,st.idx[k],R,true,B);
        if(w>0){m.add(B,w);total+=w;}
    }
    if(!m.factor())return 1.;
    double theta[5]={0,0,2,0,2};
    m.solve(theta);
    return 1./(1.+1.e-3*total*2*(theta[2]+theta[4]));
}

template<int N>
LS_HD inline void observe(Fit<N>& m,double* rhs,const double* B,double value,double w){
    m.add(B,w);
    for(int l=0;l<N;++l)rhs[l]+=w*B[l]*value;
}

// h-scaled reconstruction. Add the normal velocity jump of the two
// affine predictor extrapolations at the pair midpoint (wall: at wall).
// Preserve the existing one-sided linear gradient on free-surface rows.
template<int N>
LS_HD inline int local_gradient(Stencil st,int i,double R,const VelocitySlope* g,
    const double* u,const double* v,const double* p,const double* Q,
    double rhs,double scale,bool ddc,double& gx,double& gy){
    const int n=st.q.fluid;
    Fit<N> m{};
    double f[N]{},total=0;
    int added=0;
    for(int k=st.off[i];k<st.off[i+1];++k){
        int j=st.idx[k];double B[5];
        double w=st.observation(i,j,R,true,B);
        if(w<=0)continue;
        bool wall=j>=n;
        double dp=wall?Q[j-n]:p[j]-p[i];
        observe(m,f,B,dp,w);total+=w;
        if(!g||!g[i].valid||(!wall&&!g[j].valid))continue;
        double x=(st.q.x[j]-st.q.x[i])/st.h,y=(st.q.y[j]-st.q.y[i])/st.h;
        double r=hypot(x,y);
        if(r>=(wall?.6:1.2)||(!wall&&r<1.e-8))continue;
        double nx=wall?B[0]:x/r,ny=wall?B[1]:y/r;
        double du=u[j]-u[i],dv=v[j]-v[i];
        if(wall){
            du-=g[i].ux*x+g[i].uy*y;dv-=g[i].vx*x+g[i].vy*y;
        }else{
            du-=.5*((g[i].ux+g[j].ux)*x+(g[i].uy+g[j].uy)*y);
            dv-=.5*((g[i].vx+g[j].vx)*x+(g[i].vy+g[j].vy)*y);
        }
        double jump=nx*du+ny*dv;
        double midpoint[5]={nx,ny,nx*x,.5*(nx*y+ny*x),ny*y};
        observe(m,f,wall?B:midpoint,(wall?dp:dp/r)-.5*scale*jump,norm_weight(r,wall?.6:1.2)*st.wall_factor(j));
        added|=2;
    }
    if constexpr(N==5){
        if(ddc){
            double theta[5]={0,0,2,0,2};
            observe(m,f,theta,rhs,.001*total);
            added|=4;
        }
    }
    if(!added)return 0;
    if(!m.factor())return 32;
    m.solve(f);
    gx=f[0];gy=f[1];
    return added;
}
}

namespace ls {
// Surface-band velocity reconstruction, no geometrical surface fit. Use a
// quadratic solenoidal polynomial in 2D, eliminating v_y, v_xy and v_yy.
// Coefficients: u0,v0,u_x,u_y,v_x,u_xx/2,u_xy,u_yy/2,v_xx/2.
LS_HD inline void solenoidal_basis(double x,double y,double* a,double* b){
    a[0]=1;a[2]=x;a[3]=y;a[5]=x*x;a[6]=x*y;a[7]=y*y;
    b[1]=1;b[2]=-y;b[4]=x;b[5]=-2*x*y;b[6]=-.5*y*y;b[8]=x*x;
}
struct SmoothWeight {double xx,xy,yx,yy;};
inline void smooth_band(Stencil st,int edges,const int* mask,int* op,double* u,double* v,
                        double* du,double* dv){
    int n=st.q.fluid;
    Buffer<SmoothWeight> weights(edges);
    auto rows=weights.p;
    each(n,LS_FOR(int i){
        if(st.detached(i))return;
        bool band=mask[i];
        Fit<9> fit{};
        for(int k=st.off[i];k<st.off[i+1];++k){
            int j=st.idx[k];
            if(j>=n||st.detached(j))continue;
            double x=(st.q.x[j]-st.q.x[i])/st.h,y=(st.q.y[j]-st.q.y[i])/st.h;
            double w=norm_weight(hypot(x,y),st.base);
            if(w<=0)continue;
            if(mask[j]&&x*x+y*y<2.25)band=true;
            double a[9]{},b[9]{};
            solenoidal_basis(x,y,a,b);fit.add(a,w);fit.add(b,w);
        }
        if(!band)return;
        if(!fit.factor()){op[i]|=64;return;}
        double fx[9]={1},fy[9]={0,1},rx=0,ry=0;
        fit.solve(fx);fit.solve(fy);
        for(int k=st.off[i];k<st.off[i+1];++k){
            rows[k]={};
            int j=st.idx[k];
            if(j>=n||st.detached(j))continue;
            double x=(st.q.x[j]-st.q.x[i])/st.h,y=(st.q.y[j]-st.q.y[i])/st.h;
            double w=norm_weight(hypot(x,y),st.base);
            if(w<=0)continue;
            double a[9]{},b[9]{};
            solenoidal_basis(x,y,a,b);
            SmoothWeight r{};
            for(int l=0;l<9;++l){
                r.xx+=w*fx[l]*a[l];r.xy+=w*fx[l]*b[l];
                r.yx+=w*fy[l]*a[l];r.yy+=w*fy[l]*b[l];
            }
            rows[k]=r;rx+=fabs(r.xx)+fabs(r.xy);ry+=fabs(r.yx)+fabs(r.yy);
        }
        op[i]|=(rx<=2.&&ry<=2.)?8:64;
    });
    // Solve (1+beta) u = u_L + beta A(u) with beta=0.1. The retained
    // rows give a Jacobi contraction <= 2/11 in component infinity norm.
    D x(n),y(n),nextX(n),nextY(n);
    auto a=x.p,b=y.p,c=nextX.p,d=nextY.p;
    each(n,LS_FOR(int i){a[i]=u[i];b[i]=v[i];});
    for(int it=0;it<14;++it){
        each(n,LS_FOR(int i){
            if(!(op[i]&8)){c[i]=u[i];d[i]=v[i];return;}
            double vx=0,vy=0;
            for(int k=st.off[i];k<st.off[i+1];++k){
                int j=st.idx[k];if(j>=n)continue;
                auto r=rows[k];vx+=r.xx*a[j]+r.xy*b[j];vy+=r.yx*a[j]+r.yy*b[j];
            }
            c[i]=(10*u[i]+vx)/11;d[i]=(10*v[i]+vy)/11;
        });
        std::swap(a,c);std::swap(b,d);
    }
    each(n,LS_FOR(int i){du[i]=a[i]-u[i];dv[i]=b[i]-v[i];u[i]=a[i];v[i]=b[i];});
}
}
