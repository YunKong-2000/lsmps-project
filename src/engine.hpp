#pragma once
#include "impact.hpp"
#include "joint_wall.hpp"
#include "compatible.hpp"
#include "adjoint.hpp"
#include "local.hpp"
#include <iomanip>

namespace ls {
std::unique_ptr<LinearSolver> make_native(){return std::make_unique<Native>();}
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
inline void traces(Stencil st,double *u,double *v,bool channel=false,bool limit=false){
    auto q=st.q;
    each(q.total-q.fluid,LS_FOR(int j){
        int i=q.fluid+j;
        double a=0,b=0;
        if(!st.trace(i,st.base,u,v,a,b) && !st.trace(i,st.expanded,u,v,a,b)){
            double best=1e300;
            for(int k=st.off[i];k<st.off[i+1];++k){
                int t=st.idx[k];
                if(t>=q.fluid||st.detached(t)) continue;
                double dx=q.x[t]-q.x[i],dy=q.y[t]-q.y[i],d=dx*dx+dy*dy;
                if(d<best){best=d;a=u[t];b=v[t];}
            }
        }
        if(channel){
            Fit<6> fit{};
            double va[6]{},vb[6]{};
            for(int k=st.off[i];k<st.off[i+1];++k){
                int t=st.idx[k]; if(t>=q.fluid)continue;
                double x=(q.x[t]-q.x[i])/st.h,y=(q.y[t]-q.y[i])/st.h;
                double B[6]={1,x,y,x*x,x*y,y*y};
                double w=1-sqrt(x*x+y*y)/st.expanded;
                fit.add(B,w*w);
                for(int l=0;l<6;++l){va[l]+=w*w*B[l]*u[t];vb[l]+=w*w*B[l]*v[t];}
            }
            if(fit.factor()){fit.solve(va);fit.solve(vb);a=va[0];b=vb[0];}
        }
        if(limit){
            // Limit extrapolation on sparsely wetted wall segments. Include
            // the stationary wall in the velocity range, allowing a zero trace.
            double lo=0,hi=0,bot=0,top=0;
            for(int k=st.off[i];k<st.off[i+1];++k){
                int t=st.idx[k];if(t>=q.fluid)continue;
                lo=fmin(lo,u[t]);hi=fmax(hi,u[t]);
                bot=fmin(bot,v[t]);top=fmax(top,v[t]);
            }
            a=fmax(lo,fmin(hi,a));b=fmax(bot,fmin(top,b));
        }
        u[i]=a;v[i]=b;
    });
}
inline Vec measure_divergence(Stencil st,double* U,double* V,const int* low,const int* again,
                              I& flags,D& divFinal,Settings z){
    double* df=divFinal.p;
    int* fail=flags.p;
    traces(st,U,V,z.channel,z.rough);
    each(st.q.fluid,LS_FOR(int i){
        if(low[i]==1||low[i]==2)df[i]=0;
        else if(!st.divergence(i,again[i]?st.expanded:st.base,U,V,df[i]))fail[i]=4;
    });
    check_status(flags,"pressure correction divergence");
    return divFinal.host();
}
Result project(const Case& c,bool dump,LinearSolver* alternate){
    auto z=c.cfg;
    if(!z.dynamic && c.name!="hydrostatic" && c.name!="rotating_square")
        throw Error(2,"M2 projections are limited to hydrostatic and rotating_square");
    const auto& f=c.cloud;
    int n=int(f.x.size()),nw=int(f.walls.size()),total=n+nw;
    const double h=c.h,dt=c.dt,rho=c.rho,P=c.scale,ax=c.gx,ay=c.gy;
    D ox(f.x),oy(f.y),ou(f.u),ov(f.v),xp(total),yp(total),up(total),vp(total);
    Buffer<Wall> walls(f.walls);
    Buffer<Segment> faces(f.segments);
    auto x0=ox.p,y0=oy.p,u0=ou.p,v0=ov.p,x=xp.p,y=yp.p,u=up.p,v=vp.p;
    auto wall=walls.p;
    if(z.dynamic) add_viscosity(c,u0,v0);
    I badPredict(n),predictedClip(n),provisional(n);
    auto guarded=predictedClip.p,raw=provisional.p;
    auto rejected=badPredict.p;
    Points q{n,total,x,y,faces.p,int(f.segments.size())};
    each(total,LS_FOR(int i){
        if(i<n){
            u[i]=u0[i]+dt*ax;v[i]=v0[i]+dt*ay;
            x[i]=x0[i]+dt*u[i];y[i]=y0[i]+dt*v[i];
            rejected[i]=guarded[i]=0;
            if(z.dynamic){
                if(!(hypot(dt*u[i],dt*v[i])<h))rejected[i]=10;
                guarded[i]=constrain(q,h,x0[i],y0[i],x[i],y[i]);
                if(z.channel && (x[i]<0||x[i]>z.width+h))rejected[i]=11;
            }
        }else{
            x[i]=wall[i-n].x;y[i]=wall[i-n].y;
        }
    });
    if(z.dynamic)check_status(badPredict,"predictor");
#ifdef LSMPS_PRESSURE_REPLAY
    // Host verification executable only. Never change the advancing trajectory.
    replay::predictor(x,y,u,v);
#endif
    auto cells=bounds(f.x,f.y,f.walls,c.expanded*h);
    auto adj=neighbors(q,cells);
    auto off=adj.offset.p,idx=adj.index.p;
    Stencil st{q,wall,off,idx,h,c.support,c.expanded};
    I wet(nw),spray(n),fitFlags(n);
    auto detached=spray.p,fit=fitFlags.p;
    if(z.splash){
        classify_splash(st,detached);
        st.splash=detached;
    }
    if(z.dynamic){wet_samples(st,wet.p);st.wet=wet.p;}
    else if(nw)st.wetHeight=*std::max_element(f.y.begin(),f.y.end())+.5*h;
#ifdef LSMPS_PRESSURE_REPLAY
    replay::support(wet.p,detached);
#endif
    if(z.dynamic) regularize(st,u,v,z);
    double pairDE=dissipate(st,u,v,z.viscosityPair,dt,std::sqrt(P/rho),rho);
    traces(st,u,v,z.channel,z.rough);
    I prior(f.surface),surface(f.surface),active(n),row(n+1),flags(n),retry(n),danger(n),fallback(n);
    Buffer<unsigned> open(n);
    D bias(n),ratio(n);
    auto oldMask=prior.p;
    auto mask=surface.p,valid=active.p,rows=row.p,fail=flags.p,again=retry.p;
    auto arcs=open.p;auto risk=danger.p,low=fallback.p;auto biasOut=bias.p,ratioOut=ratio.p;
    auto dirs=directions(),half=directions(.5);
    D gx(adj.index.n),gy(adj.index.n),lap(adj.index.n),div(n),flux(nw);
    auto wx=gx.p,wy=gy.p,L=lap.p,d=div.p,Q=flux.p;
    each(nw,LS_FOR(int j){
        auto w=wall[j];
        double inlet=0;
        if(w.kind==1){
            double s=w.y/z.height;inlet=6*z.inlet*s*(1-s)+z.modeNext*sin(3.141592653589793*s);
        }
        Q[j]=w.kind==2?z.outlet:h*rho/dt*(w.nx*(u[n+j]-inlet)+w.ny*v[n+j]);
    });
    each(n,LS_FOR(int i){
        fail[i]=0;again[i]=0;fit[i]=0;
        if(!z.splash)detached[i]=0;
        for(int k=off[i];k<off[i+1];++k){
            int j=idx[k];
            double dx=x[i]-x[j],dy=y[i]-y[j];
            if(j<n&&dx*dx+dy*dy<1e-20*h*h){fail[i]=1;return;}
        }
        arcs[i]=0;risk[i]=low[i]=0;
        if(st.detached(i)){
            // Isolated drops carry their mass and momentum. There is no
            // pressure or shift acceleration, wall contact stays active.
            mask[i]=1;raw[i]=0;valid[i]=0;low[i]=2;
            biasOut[i]=ratioOut[i]=d[i]=0;
            for(int k=off[i];k<off[i+1];++k)wx[k]=wy[k]=L[k]=0.;
            return;
        }
        if(z.dynamic&&!z.channel&&z.detector!=Detector::Arc){
            auto tag=scan_surface(st,i,z,dirs);
            mask[i]=tag.surface;arcs[i]=tag.open;
        }else if(z.dynamic && !z.channel){
            arcs[i]=exposure(st,i,z.strong,dirs);
            mask[i]=starts(arcs[i],z.run)!=0;
        }
        if(z.channel)mask[i]=0;
        double radius=st.base;
        bool ok=st.weights(i,radius,wx,wy,L)&&st.divergence(i,radius,u,v,d[i]);
        Quality qualityRow{};
        if(ok)qualityRow=quality(st,i,radius,wx,wy,L);
        bool warn=!ok||qualityRow.bias>z.bias||qualityRow.ratio<=z.ratio;
        if(z.dynamic&&!mask[i]&&!z.channel&&z.detector==Detector::Arc&&warn){
            unsigned weak=exposure(st,i,z.weak,dirs);
            if((starts(weak,z.run)&&starts(exposure(st,i,z.weak,half),z.run)) ||
               (weak && (oldMask[i] || !ok || qualityRow.ratio<z.ratio))){
                mask[i]=1;arcs[i]=weak;
            }
        }
        raw[i]=mask[i];
        if(z.dynamic&&z.confirm&&mask[i]&&!z.channel){
            unsigned pass=confirm_arc(st,i,arcs[i],z,dirs);
            if(!pass && ok)mask[i]=0;
            if(pass)arcs[i]=pass;
        }
#ifdef LSMPS_PRESSURE_REPLAY
        mask[i]=replay::surface(i);
#endif
        risk[i]=warn&&!mask[i];
        if(!ok||(z.dynamic&&risk[i])){
            again[i]=1;radius=st.expanded;
            bool pOK=st.weights(i,radius,wx,wy,L);
            bool dOK=st.divergence(i,radius,u,v,d[i]);
            fit[i]=(!pOK?1:0)|(!dOK?2:0);
            ok=pOK&&dOK;
            if(!ok&&z.rankRepair){
                Stencil local=st;
                local.fitStatus=fit;
                fit[i]|=4;
                ok=local.weights(i,radius,wx,wy,L)&&local.divergence(i,radius,u,v,d[i]);
                if(!ok)fit[i]&=~4;
            }
            if(ok)qualityRow=quality(st,i,radius,wx,wy,L);
        }
        if(!ok){
            if(!z.dynamic || !mask[i]){fail[i]=2;return;}
            low[i]=linear_gradient(st,i,wx,wy,L)?1:2;
            d[i]=0;
        }
        biasOut[i]=qualityRow.bias;ratioOut[i]=qualityRow.ratio;
        if(z.dynamic&&!z.channel&&!mask[i]){
            bool rescue=qualityRow.ratio<z.ratio||qualityRow.bias>z.bias;
            if((z.geometricPressure||z.radialPressure)&&has_solid(st,i)){
                low[i]=wall_pressure_row(st,i,z,rescue,wx,wy,L);
                if(low[i]<0){fail[i]=8;return;}
                qualityRow=quality(st,i,radius,wx,wy,L);
            }else if(rescue){
                if(!rescue_row(st,i,wx,wy,L)){fail[i]=8;return;}
                low[i]=3;
                qualityRow=quality(st,i,radius,wx,wy,L);
            }
        }
        if(!mask[i] && !(z.channel&&x[i]>z.width-h) && !(qualityRow.diagonal>1e-12)){fail[i]=3;return;}
        double gain=0;
        for(int k=off[i];k<off[i+1];++k)gain+=hypot(wx[k],wy[k]);
        if(z.dynamic&&mask[i]&&ok&&(z.rough||gain>4.)){
            // Use a first degree pressure gradient for one-sided impact stencils.
            low[i]=linear_gradient(st,i,wx,wy,L)?1:2;
        }
        if(z.dynamic&&mask[i]&&low[i]){
            double linearGain=0;
            for(int k=off[i];k<off[i+1];++k)linearGain+=hypot(wx[k],wy[k]);
            if(linearGain>5.){
                // Ridge-regularized first derivatives for nearly collinear spray.
                Fit<2> m{};
                m.a[0][0]=m.a[1][1]=.1;
                for(int k=off[i];k<off[i+1];++k){
                    double B[5],w=st.observation(i,idx[k],st.expanded,true,B);
                    if(w>0)m.add(B,w);
                }
                double a[2]={1,0},b[2]={0,1};
                m.factor();m.solve(a);m.solve(b);
                for(int k=off[i];k<off[i+1];++k){
                    double B[5],w=st.observation(i,idx[k],st.expanded,true,B);
                    if(w>0){wx[k]=w*(a[0]*B[0]+a[1]*B[1]);wy[k]=w*(b[0]*B[0]+b[1]*B[1]);}
                }
            }
        }
        valid[i]=1-mask[i];
    });
    check_status(flags,"local fit");
    st.fitStatus=fit;
    I opFlags(n);
    D opScale(n),Bx(z.typeB?adj.index.n:0),By(z.typeB?adj.index.n:0);
    auto op=opFlags.p;auto scale=opScale.p,bx=Bx.p,by=By.p;
    each(n,LS_FOR(int i){
        op[i]=0;scale[i]=1.;
        if(mask[i]||st.ridge(i)||low[i])return;
        double R=again[i]?st.expanded:st.base;
        if(z.typeB)op[i]=type_b_row(st,i,mask,R,bx,by)?1:16;
        if(z.ddc)scale[i]=ddc_scale(st,i,R);
    });
    st.op=op;st.bx=bx;st.by=by;
    Buffer<VelocitySlope> slopes(z.coupled?n:0);
    auto grad=slopes.p;
    if(z.typeB||z.coupled)each(n,LS_FOR(int i){
        double R=again[i]?st.expanded:st.base;
        if(st.typeB(i))st.divergence(i,R,u,v,d[i]);
        if(grad)grad[i]=slope(st,i,R,u,v);
    });
#ifdef LSMPS_PRESSURE_REPLAY
    replay::sources(d,Q,mask,again);
#endif
    const bool joint=z.wallDiv!=WallDivergence::Independent;
    D ppeDiv(joint?n:0);
    auto used=ppeDiv.p;
    if(joint)each(n,LS_FOR(int i){used[i]=d[i];});
    int m=offsets(active,row);
    if(m==n&&!z.channel)throw Error(4,"unanchored pressure domain");
    const bool dual=z.adjointIters>0;
    if(dual&&dump)throw Error(2,"adjoint projection is matrix-free");
    I counts(dual?0:m),ptr(dual?1:m+1);
    auto num=counts.p,rp=ptr.p;
    if(!dual)each(n,LS_FOR(int i){
        if(!mask[i]){
            int size=1;
            if(z.channel&&x[i]>z.width-h){
                // Eliminate a linear outlet trace. Interpolate the prescribed
                // edge pressure from this sample and its upstream neighbors.
                double sum=0;
                for(int k=off[i];k<off[i+1];++k){
                    int j=idx[k];L[k]=0;
                    if(j<n&&x[j]<z.width-1.3*h){
                        double t=(x[i]-x[j])/h,dy=(y[i]-y[j])/h;
                        double a=norm_weight(hypot(t,dy),st.base);
                        sum+=a;
                        L[k]=a*(z.width-x[i])/(z.width-x[j]);
                    }
                }
                if(!(sum>0)){num[rows[i]]=0;fail[i]=7;return;}
                for(int k=off[i];k<off[i+1];++k)L[k]/=sum;
            }
            for(int k=off[i];k<off[i+1];++k) {
                int j=idx[k];
                if(j<n&&!mask[j]&&L[k]!=0) ++size;
            }
            num[rows[i]]=size;
        }
    });
    if(z.channel)check_status(flags,"outlet");
    int nnz=dual?0:offsets(counts,ptr);
    D val(nnz),rhs(m),unknown(m);
    I column(nnz);
    auto a=val.p,b=rhs.p,p=unknown.p;
    auto col=column.p;
    D prev(c.previousPressure);
    auto guess=prev.p;
    if(!dual)each(n,LS_FOR(int i){
        if(mask[i])return;
        int r=rows[i],k0=rp[r],pos=k0+1;
        double diagonal=0,source=-h*h*rho/dt*d[i];
        double wallSum=0;
        bool near=joint&&has_solid(st,i);
        for(int k=off[i];k<off[i+1];++k){
            int j=idx[k];
            if(j>=n){
                if(wall[j-n].kind==2)diagonal+=L[k];
                if(near)wallSum+=L[k]*Q[j-n];
                else source+=L[k]*Q[j-n];
            }
            else{
                diagonal+=L[k]; // Include zero-pressure Dirichlet neighbors.
                if(!mask[j] && L[k]!=0){col[pos]=rows[j];a[pos++]=-L[k];}
            }
        }
        if(near){
            auto rowSource=joint_source(st,i,L,u,v,z.wallDiv);
            source=-rho*h/dt*rowSource.net;
            used[i]=(rowSource.net+dt/(rho*h)*wallSum)/h;
            op[i]|=128|(rowSource.fallback?256:0);
        }
        if(z.channel&&x[i]>z.width-h){
            source=(1-diagonal)*z.outlet;
            diagonal=1;
        }
        if(pos!=rp[r+1] || !(diagonal>0)){fail[i]=3;return;}
        col[k0]=r;a[k0]=diagonal;
        b[r]=source/P;p[r]=guess?guess[i]/P:0;
        if(z.ddc){
            for(int k=k0;k<pos;++k)a[k]*=scale[i];
            b[r]*=scale[i];
        }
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
    if(!dual)out.report=solver.solve(A,b,p,c.control);
    if(joint)out.ppeDiv=ppeDiv.host();
    D pressure(n),un(total),vn(total),xn(n),yn(n),divFinal(n);
    auto pr=pressure.p,U=un.p,V=vn.p,X=xn.p,Y=yn.p,df=divFinal.p;
    if(dual){
        ConstraintData C(st,int(adj.index.n),mask,again,z.wallWeight,false);
        auto* shared=dynamic_cast<Native*>(&solver);
        out.report=adjoint_pressure(C.view(st),z.adjointIters,u,v,U,V,pr,rho,dt,out.lineScale,
                                     shared?shared->context:native.context);
    }else each(n,LS_FOR(int i){pr[i]=mask[i]?0:P*p[rows[i]];});
    D localX(n),localY(n);
    auto du=localX.p,dv=localY.p;
    if(dual)each(n,LS_FOR(int i){
        du[i]=dv[i]=0;
        bool drift=z.openTank&&z.slip&&z.nu==0&&!z.rough;
        X[i]=x0[i]+dt*(drift?u0[i]:U[i]);Y[i]=y0[i]+dt*(drift?v0[i]:V[i]);
    });
    else each(n,LS_FOR(int i){
        double dx=0,dy=0;
        for(int k=off[i];k<off[i+1];++k){
            int j=idx[k];
            double delta=j<n?pr[j]-pr[i]:Q[j-n]-(wall[j-n].kind==2?pr[i]:0);
            dx+=wx[k]*delta; dy+=wy[k]*delta;
        }
        du[i]=dv[i]=0;
        if((z.coupled||z.ddc)&&!st.ridge(i)&&low[i]<2){
            double xg=dx,yg=dy,s=rho*h/dt;
            if(!low[i]){
                op[i]|=local_gradient<5>(st,i,again[i]?st.expanded:st.base,grad,u,v,pr,Q,
                                         s*h*d[i],s,z.ddc,xg,yg);
            }else if(z.coupled){
                op[i]|=local_gradient<2>(st,i,st.expanded,grad,u,v,pr,Q,0,s,false,xg,yg);
            }
            du[i]=(dx-xg)/s;dv[i]=(dy-yg)/s;dx=xg;dy=yg;
        }
        U[i]=u[i]-dt/(rho*h)*dx;V[i]=v[i]-dt/(rho*h)*dy;
        // For the smooth, inviscid standing wave use drift then kick.
        bool drift=z.dynamic&&z.openTank&&z.slip&&z.nu==0&&!z.rough;
        X[i]=x0[i]+dt*(drift?u0[i]:U[i]);Y[i]=y0[i]+dt*(drift?v0[i]:V[i]);
    });
    if(z.dynamic){
        D mag(n),energy(n),delta(n);
        auto e=mag.p,k=energy.p,change=delta.p;
        each(n,LS_FOR(int i){
            e[i]=u[i]*u[i]+v[i]*v[i];k[i]=U[i]*U[i]+V[i]*V[i];
            change[i]=(U[i]-u[i])*(U[i]-u[i])+(V[i]-v[i])*(V[i]-v[i]);
        });
        auto kinetic=[&](const D& t){
            auto a=t.host();
            return .5*rho*h*h*std::accumulate(a.begin(),a.end(),0.);
        };
        out.predictorKE=kinetic(mag);out.projectedKE=kinetic(energy);out.correctionKE=kinetic(delta);
        if(dual&&!(out.projectedKE<=out.predictorKE+1.e-10*(1+out.predictorKE)))
            throw Error(6,"adjoint projection increased kinetic energy");
    }
    out.deltaX.assign(n,0);out.deltaY.assign(n,0);
    // Keep the production divergence (including nonlinear wall limiting)
    // separate from the linear constraints used by the Krylov iteration.
    if(z.dynamic)out.divPressure=measure_divergence(st,U,V,low,again,flags,divFinal,z);
    if(z.smooth){
        D sx(n),sy(n);
        smooth_band(st,int(adj.index.n),mask,op,U,V,sx.p,sy.p);
        out.smoothDU=sx.host();out.smoothDV=sy.host();
        if(!z.projectionIters)
            out.divRepair=measure_divergence(st,U,V,low,again,flags,divFinal,z);
    }
    if(z.projectionIters){
        auto oldU=un.host(),oldV=vn.host();
        ConstraintData cc(st,int(adj.index.n),mask,again,z.wallWeight,z.surfaceRows);
        out.repair.skipped=cc.skipped;
        auto* shared=dynamic_cast<Native*>(&solver);
        correct_defect(cc.view(st),U,V,z.projectionIters,shared?shared->context:native.context,out.repair);
        out.repair.energy*=rho*h*h;
        out.divRepair=measure_divergence(st,U,V,low,again,flags,divFinal,z);
        auto newU=un.host(),newV=vn.host();
        for(int i=0;i<n;++i){out.deltaX[i]=newU[i]-oldU[i];out.deltaY[i]=newV[i]-oldV[i];}
    }
    if(z.smooth||z.projectionIters)each(n,LS_FOR(int i){
        bool drift=z.openTank&&z.slip&&z.nu==0&&!z.rough;
        X[i]=x0[i]+dt*(drift?u0[i]:U[i]);Y[i]=y0[i]+dt*(drift?v0[i]:V[i]);
    });
    D deltaV(n);
    auto clip=deltaV.p;
    each(n,LS_FOR(int i){
        clip[i]=0;
        if(z.dynamic && constrain(q,h,x0[i],y0[i],X[i],Y[i])){
            double vx=(X[i]-x0[i])/dt,vy=(Y[i]-y0[i])/dt;
            clip[i]=hypot(vx-U[i],vy-V[i]);U[i]=vx;V[i]=vy;
        }
    });
    traces(st,U,V,z.channel,z.rough);
    each(n,LS_FOR(int i){
        if(low[i]==1||low[i]==2)df[i]=0;
        else if(!st.divergence(i,again[i]?st.expanded:st.base,U,V,df[i])) fail[i]=4;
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
    auto contact=deltaV.host();
    for(int i=0;i<n;++i)if(contact[i]>0){
        out.contacts++;out.impulse+=c.rho*f.area[i]*contact[i];
    }
    out.pairDE=pairDE;
    if(!z.dynamic)out.divPressure=out.divAfter;
    if(!z.projectionIters&&!z.smooth)out.divRepair=out.divPressure;
    out.operators=opFlags.host();out.ddcScale=opScale.host();out.localDU=localX.host();out.localDV=localY.host();
    out.splash=spray.host();out.fitStatus=fitFlags.host();
    out.surface=surface.host();
    out.normalFlux=flux.host();
    out.bias=bias.host();out.ratio=ratio.host();out.arcs=open.host();out.risk=danger.host();
    if(z.detector==Detector::Shibata){
        out.litBins.swap(out.arcs);
        out.arcs.assign(n,0);
    }
    out.risks=std::accumulate(out.risk.begin(),out.risk.end(),0);
    out.order=fallback.host();out.guard=predictedClip.host();out.provisional=provisional.host();
    for(int v:out.order)if(v)++out.lowOrder;
    out.row=row.host();out.row.resize(n);
    for(int i=0;i<n;++i) if(out.surface[i])out.row[i]=-1;
    if(!dual)out.ptr=ptr.host();
    if(z.trace){
        out.wx=gx.host();out.wy=gy.host();out.beta=lap.host();
        out.wallDV=contact;out.projectU=out.u;out.projectV=out.v;
        out.offset=adj.offset.host();out.neighbor=adj.index.host();
    }
    if(dump){
        out.val=val.host();out.col=column.host();out.rhs=rhs.host();
        out.offset=adj.offset.host();out.neighbor=adj.index.host();
    }
    return out;
}
}
