#pragma once
#include "fit.hpp"
#include "bicgstab.hpp"
#include <iomanip>

namespace ls {
Device device(){
#ifdef __CUDACC__
    CUDA_CALL(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA_CALL(cudaGetDeviceProperties(&prop,0));
    Device d;
    d.name=prop.name; d.backend="cuda";
    d.arch="sm_"+std::to_string(prop.major)+std::to_string(prop.minor);
    std::ostringstream id;
    for(unsigned char c:prop.uuid.bytes) id<<std::hex<<std::setw(2)<<std::setfill('0')<<int(c);
    d.uuid=id.str();
    CUDA_CALL(cudaDriverGetVersion(&d.driver));
    CUDA_CALL(cudaRuntimeGetVersion(&d.runtime));
    size_t freeMem,total;
    CUDA_CALL(cudaMemGetInfo(&freeMem,&total));
    d.freeBytes=freeMem;
    return d;
#else
    return {"CPU verification","none","host","reference"};
#endif
}
inline void check_status(const I& flags,const char* stage){
    auto f=flags.host();
    for(size_t i=0;i<f.size();++i) if(f[i])
        throw Error(4,std::string(stage)+" at particle "+std::to_string(i)+", reason "+std::to_string(f[i]));
}
// Wall samples that have no liquid neighbor are dry. For an under-supported
// fringe, the nearest visible trace is exact for the constant M2 tank predictor.
inline void traces(Stencil st,double *u,double *v){
    auto q=st.q;
    each(q.total-q.fluid,LS_FOR(int j){
        int i=q.fluid+j;
        double a=0,b=0;
        if(!st.trace(i,st.base,u,v,a,b) && !st.trace(i,st.expanded,u,v,a,b)){
            double best=1e300;
            for(int k=st.off[i];k<st.off[i+1];++k){
                int t=st.idx[k];
                if(t>=q.fluid) continue;
                double dx=q.x[t]-q.x[i],dy=q.y[t]-q.y[i],d=dx*dx+dy*dy;
                if(d<best){best=d;a=u[t];b=v[t];}
            }
        }
        u[i]=a;v[i]=b;
    });
}
Result project(const Case& c,bool dump,LinearSolver* alternate){
    if(c.name!="hydrostatic" && c.name!="rotating_square")
        throw Error(2,"M2 projections are limited to hydrostatic and rotating_square");
    const auto& f=c.cloud;
    int n=int(f.x.size()),nw=int(f.walls.size()),total=n+nw;
    const double h=c.h,dt=c.dt,rho=c.rho,P=c.scale,ax=c.gx,ay=c.gy;
    D ox(f.x),oy(f.y),ou(f.u),ov(f.v),xp(total),yp(total),up(total),vp(total);
    Buffer<Wall> walls(f.walls);
    Buffer<Segment> faces(f.segments);
    auto x0=ox.p,y0=oy.p,u0=ou.p,v0=ov.p,x=xp.p,y=yp.p,u=up.p,v=vp.p;
    auto wall=walls.p;
    each(total,LS_FOR(int i){
        if(i<n){
            u[i]=u0[i]+dt*ax;v[i]=v0[i]+dt*ay;
            x[i]=x0[i]+dt*u[i];y[i]=y0[i]+dt*v[i];
        }else{
            x[i]=wall[i-n].x;y[i]=wall[i-n].y;
        }
    });
    Points q{n,total,x,y,faces.p,int(f.segments.size())};
    double loX=f.x.front(),loY=f.y.front(),hiX=loX,hiY=loY;
    auto include=[&](double a,double b){
        loX=std::min(loX,a);loY=std::min(loY,b);hiX=std::max(hiX,a);hiY=std::max(hiY,b);
    };
    // The initial bounds are available on the host before the single projection.
    for(int i=0;i<n;++i) include(f.x[i]+dt*(f.u[i]+ax*dt),f.y[i]+dt*(f.v[i]+ay*dt));
    for(auto w:f.walls) include(w.x,w.y);
    if(c.name=="hydrostatic" && loY<0) throw Error(4,"predicted particle crosses bed");
    double width=c.expanded*h;
    Cells cells{loX-width,loY-width,width,int((hiX-loX)/width)+4,int((hiY-loY)/width)+4};
    if(1LL*cells.nx*cells.ny>2147483647) throw Error(4,"cell grid overflow");
    auto adj=neighbors(q,cells);
    auto off=adj.offset.p,idx=adj.index.p;
    Stencil st{q,wall,off,idx,h,c.support,c.expanded};
    if(nw) st.wetHeight=*std::max_element(f.y.begin(),f.y.end())+.5*h;
    traces(st,u,v);
    I surface(f.surface),active(n),row(n+1),flags(n),retry(n);
    auto mask=surface.p,valid=active.p,rows=row.p,fail=flags.p,again=retry.p;
    each(n,LS_FOR(int i){valid[i]=1-mask[i];});
    int m=offsets(active,row);
    if(m<=0||m==n) throw Error(4,"expected both free surface and interior rows");
    I counts(m),ptr(m+1);
    auto num=counts.p,rp=ptr.p;
    // Retain edge weights for a single-step operator audit and pressure gradient.
    D gx(adj.index.n),gy(adj.index.n),lap(adj.index.n),div(n),flux(nw);
    auto wx=gx.p,wy=gy.p,L=lap.p,d=div.p,Q=flux.p;
    each(nw,LS_FOR(int j){Q[j]=h*rho/dt*(wall[j].nx*u[n+j]+wall[j].ny*v[n+j]);});
    each(n,LS_FOR(int i){
        fail[i]=0;again[i]=0;
        for(int k=off[i];k<off[i+1];++k){
            int j=idx[k];
            double dx=x[i]-x[j],dy=y[i]-y[j];
            if(dx*dx+dy*dy<1e-20*h*h){fail[i]=1;return;}
        }
        double radius=st.base;
        if(!st.weights(i,radius,wx,wy,L)||!st.divergence(i,radius,u,v,d[i])){
            again[i]=1;radius=st.expanded;
            if(!st.weights(i,radius,wx,wy,L)||!st.divergence(i,radius,u,v,d[i])){
                fail[i]=2;return;
            }
        }
        if(!mask[i]){
            int size=1;
            for(int k=off[i];k<off[i+1];++k) {
                int j=idx[k];
                if(j<n&&!mask[j]&&L[k]!=0) ++size;
            }
            num[rows[i]]=size;
        }
    });
    check_status(flags,"local fit");
    int nnz=offsets(counts,ptr);
    D val(nnz),rhs(m),unknown(m);
    I column(nnz);
    auto a=val.p,b=rhs.p,p=unknown.p;
    auto col=column.p;
    each(n,LS_FOR(int i){
        if(mask[i])return;
        int r=rows[i],k0=rp[r],pos=k0+1;
        double diagonal=0,source=-h*h*rho/dt*d[i];
        for(int k=off[i];k<off[i+1];++k){
            int j=idx[k];
            if(j>=n) source+=L[k]*Q[j-n];
            else{
                diagonal+=L[k]; // Include zero-pressure Dirichlet neighbors.
                if(!mask[j] && L[k]!=0){col[pos]=rows[j];a[pos++]=-L[k];}
            }
        }
        if(pos!=rp[r+1] || !(diagonal>0)){fail[i]=3;return;}
        col[k0]=r;a[k0]=diagonal;
        b[r]=source/P;p[r]=0;
        for(int k=k0+1;k<pos;++k){
            int key=col[k],l=k;double value=a[k];
            while(l>k0&&col[l-1]>key){col[l]=col[l-1];a[l]=a[l-1];--l;}
            col[l]=key;a[l]=value;
        }
    });
    check_status(flags,"PPE assembly");
    Result out;
    Native native;
    CsrView A{m,nnz,rp,col,a};
    auto& solver=alternate?*alternate:static_cast<LinearSolver&>(native);
    out.report=solver.solve(A,b,p,c.control);
    D pressure(n),un(total),vn(total),xn(n),yn(n),divFinal(n);
    auto pr=pressure.p,U=un.p,V=vn.p,X=xn.p,Y=yn.p,df=divFinal.p;
    each(n,LS_FOR(int i){pr[i]=mask[i]?0:P*p[rows[i]];});
    each(n,LS_FOR(int i){
        double dx=0,dy=0;
        for(int k=off[i];k<off[i+1];++k){
            int j=idx[k];
            double delta=j<n?pr[j]-pr[i]:Q[j-n];
            dx+=wx[k]*delta; dy+=wy[k]*delta;
        }
        U[i]=u[i]-dt/(rho*h)*dx;V[i]=v[i]-dt/(rho*h)*dy;
        X[i]=x0[i]+dt*U[i];Y[i]=y0[i]+dt*V[i];
    });
    traces(st,U,V);
    each(n,LS_FOR(int i){
        if(!st.divergence(i,again[i]?st.expanded:st.base,U,V,df[i])) fail[i]=4;
        if(!(fabs(X[i])+fabs(Y[i])+fabs(U[i])+fabs(V[i])+fabs(pr[i])+fabs(df[i])<1.e300))
            fail[i]=5;
    });
    check_status(flags,"velocity correction");
    auto liquid=[n](const D& src){Vec values=src.host();values.resize(n);return values;};
    out.xp=liquid(xp);out.yp=liquid(yp);out.up=liquid(up);out.vp=liquid(vp);
    out.u=liquid(un);out.v=liquid(vn);out.x=xn.host();out.y=yn.host();
    out.pressure=pressure.host();out.div=div.host();out.divAfter=divFinal.host();
    auto expanded=retry.host();
    out.expanded=std::accumulate(expanded.begin(),expanded.end(),0);
    out.row=row.host();out.row.resize(n);
    for(int i=0;i<n;++i) if(f.surface[i])out.row[i]=-1;
    out.ptr=ptr.host();
    if(dump){
        out.val=val.host();out.col=column.host();out.rhs=rhs.host();
        out.offset=adj.offset.host();out.neighbor=adj.index.host();
    }
    return out;
}
}
