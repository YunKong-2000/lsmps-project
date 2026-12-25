#pragma once
#include "engine.hpp"

namespace ls {
inline void test_cloud(bool perturb,bool barrier,bool tank=false){
    Vec x,y;
    for(int i=0;i<9;++i)for(int j=0;j<9;++j){
        x.push_back(j+.5+(perturb?.13*std::sin(7*i+j):0));
        y.push_back(i+.5+(perturb?.13*std::cos(i+3*j):0));
    }
    std::vector<Segment> faces;
    if(barrier) faces.push_back({4.,0.,4.,9.});
    int fluid=int(x.size());
    std::vector<Wall> walls;
    if(tank){
        for(int k=0;k<9;++k){
            walls.push_back({k+.5,0,0,-1,1,0});
            walls.push_back({0,k+.5,-1,0,1,1});
        }
        for(auto w:walls){x.push_back(w.x);y.push_back(w.y);}
    }
    Buffer<Wall> samples(walls);
    Buffer<Segment> seg(faces);
    int n=int(x.size());
    D X(x),Y(y);
    Points pts{fluid,n,X.p,Y.p,seg.p,int(faces.size())};
    auto edges=neighbors(pts,{-4,-4,3.8,6,6});
    auto ptr=edges.offset.host(),col=edges.index.host();
    for(int i=0;i<n;++i){
        Ind actual(col.begin()+ptr[i],col.begin()+ptr[i+1]),expected;
        std::sort(actual.begin(),actual.end());
        for(int j=0;j<n;++j) if(i!=j && std::hypot(x[i]-x[j],y[i]-y[j])<3.8 &&
            (!barrier||(x[i]<4)==(x[j]<4))) expected.push_back(j);
        if(actual!=expected) throw Error(4,"neighbor set mismatch");
    }
    Stencil st{pts,samples.p,edges.offset.p,edges.index.p,1,3.1,3.8};
    if(tank){
        // Includes both fluid->wall and wall->fluid contributions.
        I wet(Ind(walls.size(),1)), retry(Ind(fluid,0));
        Ind labels(fluid);
        for(int i=0;i<fluid;++i)labels[i]=y[i]>8||x[i]>8;
        I free(labels);
        st.wet=wet.p;
        Vec u(n),v(n),p(n);
        for(int i=0;i<n;++i){
            u[i]=std::sin(i*.21);v[i]=std::cos(i*.19);p[i]=std::sin(i*1.1);
        }
        for(bool surfaceRows:{true,false}){
            ConstraintData mat(st,int(col.size()),free.p,retry.p,.25,surfaceRows);
            auto C=mat.view(st);
            D U(u),V(v),P(p),W(n),tx(n),ty(n);
            C.apply(U.p,V.p,W.p);C.adjoint(P.p,tx.p,ty.p);
            auto w=W.host(),xx=tx.host(),yy=ty.host();
            double lhs=0,rhs=0;
            for(int i=0;i<n;++i)lhs+=p[i]*w[i];
            for(int i=0;i<fluid;++i)rhs+=xx[i]*u[i]+yy[i]*v[i];
            if(!(std::abs(lhs-rhs)<1e-11))throw Error(6,"C and transpose fail inner product check");
            SolverContext context;
            if(!surfaceRows){
                D newX(n),newY(n),pressure(fluid);
                double lineScale=1.;
                auto info=adjoint_pressure(C,24,U.p,V.p,newX.p,newY.p,pressure.p,1.,.1,lineScale,context);
                auto a=newX.host(),b=newY.host(),pr=pressure.host();
                double orth=0,before=0,after=0;
                for(int i=0;i<fluid;i++){
                    orth+=a[i]*(u[i]-a[i])+b[i]*(v[i]-b[i]);
                    before+=u[i]*u[i]+v[i]*v[i];after+=a[i]*a[i]+b[i]*b[i];
                    if(labels[i]&&pr[i]!=0.)throw Error(6,"adjoint free-surface pressure");
                }
                if(!(after<=before&&fabs(orth)<1.e-8*before&&info.iterations>0))
                    throw Error(6,"adjoint projection energy: start "+std::to_string(before)+" end "+std::to_string(after)+" normalized cross term x 1e10 "+std::to_string(1.e10*orth/before));
            }
            ProjectionReport report;
            correct_defect(C,U.p,V.p,1000,context,report);
            if(!(report.after<1.e-4*report.before&&report.energy<0))
                throw Error(6,"constraint test residual ratio "+std::to_string(report.after/report.before));
            // Affine incompressible stagnation flow has zero normal velocity on x=0 and y=0.
            Vec vx=x,vy=y;
            for(double& value:vy)value=-value;
            D Xv(vx),Yv(vy);
            ProjectionReport affine;
            correct_defect(C,Xv.p,Yv.p,32,context,affine);
            if(!(affine.before<1.e-11&&affine.maxChange<1.e-11))
                throw Error(6,"divergence-free affine field changed");
        }
    }
    if(perturb&&!barrier&&!tank){
        // Reproduce a divergence-free quadratic velocity and a quadratic
        // pressure. A midpoint velocity jump vanishes for affine data.
        Vec vx(n),vy(n),pressure(n);
        for(int i=0;i<n;++i){
            vx[i]=x[i]*x[i]+y[i];
            vy[i]=x[i]-2*x[i]*y[i];
            pressure[i]=2*x[i]*x[i]+3*x[i]*y[i]-y[i]*y[i]+x[i];
        }
        D U(vx),V(vy),P(pressure),du(n),dv(n),Bx(col.size()),By(col.size());
        I labels(Ind(n,1)),ops(Ind(n,0)),status(n);
        auto mask=labels.p,op=ops.p,fail=status.p;
        auto bx=Bx.p,by=By.p,u=U.p,v=V.p,p=P.p;
        Stencil trial=st;
        trial.bx=bx;trial.by=by;trial.op=op;
        each(n,LS_FOR(int i){
            fail[i]=0;
            if(!type_b_row(st,i,mask,3.1,bx,by))return;
            op[i]=1;
            double div=0;
            trial.divergence(i,3.1,u,v,div);
            if(!(fabs(div)<1e-8))fail[i]=1;
        });
        check_status(status,"Type B polynomial");
        if(!ops.at(40))throw Error(6,"interior Type B inactive");
        smooth_band(trial,int(col.size()),mask,op,u,v,du.p,dv.p);
        if(!(ops.at(40)&8))throw Error(6,"smoother inactive");
        for(double change:du.host())if(!(fabs(change)<1.e-8))throw Error(6,"solenoidal u changed");
        for(double change:dv.host())if(!(fabs(change)<1.e-8))throw Error(6,"solenoidal v changed");
        D Xfield(x),Yfield(y);
        auto xx=Xfield.p,yy=Yfield.p;
        Buffer<VelocitySlope> slopeField(n);auto g=slopeField.p;
        each(n,LS_FOR(int i){g[i]=slope(trial,i,3.1,xx,yy);});
        each(n,LS_FOR(int i){
            double a=0,b=0;
            int bits=local_gradient<5>(st,i,3.1,g,xx,yy,p,nullptr,2.,3.,true,a,b);
            double s=ddc_scale(st,i,3.1);
            if(!(fabs(a-4*xx[i]-3*yy[i]-1)<1.e-8&&fabs(b-3*xx[i]+2*yy[i])<1.e-8&&
                 s>0&&s<1&&(bits&4)))fail[i]=2;
            if(i==40&&!(bits&2))fail[i]=3;
        });
        check_status(status,"midpoint and DDC polynomial");
    }
    st.wet=nullptr;
    D gx(col.size()),gy(col.size()),lap(col.size());
    auto a=gx.p,b=gy.p,l=lap.p;
    I flag(fluid);
    auto status=flag.p;
    if(tank){
        each(fluid,LS_FOR(int i){
            status[i]=!radial_pressure(st,i,st.base,a,b,l);
        });
        check_status(flag,"radial pressure moments");
        auto cx=gx.host(),cy=gy.host(),cl=lap.host();
        for(int i=0;i<fluid;++i){
            double px=0,py=0,laplace=0;
            for(int k=ptr[i];k<ptr[i+1];++k){
                int j=col[k];
                double X=x[j]-x[i],Y=y[j]-y[i];
                double val=X-2*Y+.3*(X*X+Y*Y);
                if(j>=fluid){
                    auto w=walls[j-fluid];
                    val=(1+.6*X)*w.nx+(-2+.6*Y)*w.ny;
                }
                px+=cx[k]*val;py+=cy[k]*val;laplace+=cl[k]*val;
            }
            if(!(fabs(px-1)<1.e-9&&fabs(py+2)<1.e-9&&fabs(laplace-1.2)<1.e-9))
                throw Error(6,"inconsistent radial Neumann row");
        }
    }
    each(fluid,LS_FOR(int i){status[i]=!st.weights(i,3.1,a,b,l);});
    check_status(flag,"polynomial test");
    if(tank){
        for(int test=0;test<3;++test){
            // A gradient of a quadratic, rigid spin, and a general affine shear.
            Vec U(n),V(n);
            for(int j=0;j<n;++j){
                U[j]=test==1?-y[j]:1.+.4*x[j]+(test==0?.3:-1.2)*y[j];
                V[j]=test==1?x[j]:-2.+.3*x[j]+.1*y[j];
            }
            D u(U),v(V);
            auto up=u.p,vp=v.p;
            each(fluid,LS_FOR(int i){
                double flux=0.;
                for(int k=st.off[i];k<st.off[i+1];++k){
                    int j=st.idx[k];
                    if(j<fluid)continue;
                    auto w=st.wall[j-fluid];
                    flux+=l[k]*(w.nx*up[j]+w.ny*vp[j]);
                }
                auto corrected=joint_source(st,i,l,up,vp,WallDivergence::Affine);
                auto edge=joint_source(st,i,l,up,vp,WallDivergence::Edge);
                double target=test==1?0.:.5;
                status[i]=corrected.fallback||!(fabs(corrected.net+flux-target)<1.e-9)
                    ||(test==0&&!(fabs(edge.net+flux-target)<1.e-9));
            });
            check_status(flag,"affine wall divergence");
        }
    }
    auto ax=gx.host(),ay=gy.host(),al=lap.host();
    for(int i=0;i<fluid;++i) for(int d=0;d<6;++d){
        double sx=0,sy=0,sl=0;
        for(int k=ptr[i];k<ptr[i+1];++k){
            double dx=x[col[k]]-x[i],dy=y[col[k]]-y[i];
            double diff[]={0,dx,dy,dx*dx,dx*dy,dy*dy};
            double z=diff[d];
            if(col[k]>=fluid){
                auto w=walls[col[k]-fluid];
                double normal[]={0,w.nx,w.ny,2*dx*w.nx,dy*w.nx+dx*w.ny,2*dy*w.ny};
                z=normal[d];
            }
            sx+=ax[k]*z;sy+=ay[k]*z;sl+=al[k]*z;
        }
        if(std::abs(sx-(d==1))>1e-9||std::abs(sy-(d==2))>1e-9||
           std::abs(sl-2*(d==3||d==5))>1e-9)throw Error(4,"polynomial error");
    }
}
// An isolated pair must not acquire net impulse or angular momentum.
// A rigid translation and relative transverse velocity are both in the null space.
inline void test_pair(){
    D x(Vec{0.,.7}),y(Vec{0.,0.}),u(Vec{3.,-1.}),v(Vec{1.,2.});
    I ptr(Ind{0,1,2}),idx(Ind{1,0});
    Points q{2,2,x.p,y.p,nullptr,0};
    Stencil st{q,nullptr,ptr.p,idx.p,1,3.1,3.8};
    double loss=dissipate(st,u.p,v.p,1.5,.1,1.7,1000.);
    auto a=u.host(),b=v.host();
    if(!(loss<0 && std::abs(a[0]+a[1]-2)<1.e-12 && b[0]==1. && b[1]==2.))
        throw Error(6,"pair impulse or dissipation regression");
    D t(Vec{3.,3.});
    if(dissipate(st,t.p,v.p,1.5,.1,1.7,1000.)!=0.)
        throw Error(6,"pair dissipation on rigid motion");
}
// Extracted from the 6.25 mm A100 last accepted state (step 2096).
// Keep only the isolated cluster and the four visible wall samples.
inline void test_splash(){
    Case c{};
    c.h=.00625;c.rho=1000;c.scale=2943;c.gy=-9.81;c.dt=1.6465210733213573e-8;
    c.cfg.nu=1e-6;c.cfg.dynamic=c.cfg.rough=c.cfg.confirm=c.cfg.openTank=true;
    c.cfg.width=1.61;c.cfg.height=.60;c.cfg.filter=0;
    c.cfg.projectionIters=16;
    auto& f=c.cloud;
    f.id={190,765,958,1054};
    f.x={1.6095019600205787,1.6065060974643537,1.6064993966166454,1.608131477478596};
    f.y={.5981371207523536,.5969061377403023,.6056363519392477,.6021933054152323};
    f.u={-.048844738732248066,.31403729363834754,.15696373455044288,.028987140607424213};
    f.v={2.6937303603809757,1.972597746052635,2.6794278847193285,2.888975056745693};
    f.surface={0,1,1,1};f.area.assign(4,c.h*c.h);
    f.segments.push_back({1.61,0,1.61,.60});
    for(int k=0;k<4;++k)f.walls.push_back({1.61,.60-(k+.5)*c.h,1,0,c.h,0});
    bool refused=false;
    try{project(c,false);}
    catch(const Error& e){refused=e.code==4&&std::string(e.what()).find("local fit at particle 0, reason 2")!=std::string::npos;}
    if(!refused)throw Error(6,"lost unmodified ID 190 failure");
    c.cfg.rankRepair=true;
    auto fixed=project(c,false);
    if(fixed.fitStatus[0]!=7||fixed.surface[0]||fixed.row[0]<0||!std::isfinite(fixed.pressure[0]))
        throw Error(6,"internal ridge fallback lost its pressure row");
    c.cfg.splash=true;c.cfg.rankRepair=false;
    auto spray=project(c,false);
    for(int i=0;i<4;++i){
        if(spray.splash[i]!=4||!spray.surface[i]||spray.row[i]!=-1||spray.pressure[i]!=0||
           spray.u[i]!=f.u[i]||fabs(spray.v[i]-f.v[i]-c.dt*c.gy)>1.e-12)
            throw Error(6,"detached cluster pressure or acceleration");
    }
    // A one-dimensional connected arm with sparse endpoints plus a lone drop.
    // Then bridge the gap and recompute labels, as on reentry.
    auto labels=[&](double last){
        Geometry g(c,Vec{0.,.01,.02,.03,.04,last},Vec(6,.3));
        I sizes(6);
        classify_splash(g.stencil,sizes.p);
        return sizes.host();
    };
    if(labels(.08)!=Ind{0,0,0,0,0,1}||labels(.05)!=Ind(6,0))
        throw Error(6,"thin arm or splash reentry classification failed");
}
// Curvature is independent of pair ordering and rotates with the wall.
// With d=.7 the soft normal has eigenvalue -2*(.98/.7-1)=-.8.
inline void test_tensor_shift(){
    I flag(8);
    auto bad=flag.p;
    each(8,LS_FOR(int i){
        double a=.37*i,nx=cos(a),ny=sin(a),x,y;
        ContactTensor T{};
        T.add(-.7*ny,.7*nx);T.add(.7*ny,-.7*nx);
        double s=T.release(nx,ny,x,y);
        bad[i]=!(fabs(s-.8)<1.e-12&&fabs(x-nx)<1.e-12&&fabs(y-ny)<1.e-12);
        T.add(.7*nx,.7*ny);T.add(-.7*nx,-.7*ny);
        if(T.release(nx,ny,x,y)!=0)bad[i]=2;
        Settings z{};z.width=z.height=10;z.unilateral=z.channel=true;
        bool left=(i&1),bottom=(i&2),inward=(i&4);
        x=(left==inward)?1.:-1.;y=(bottom==inward)?1.:-1.;
        project_wall_shift(x,y,left?.5:9.5,bottom?.5:9.5,true,true,z);
        if(fabs(x)!=int(inward)||fabs(y)!=int(inward))bad[i]=3;
    });
    check_status(flag,"tensor direction or wall cone");

    // Stationary compressed patch. Only the near-wall column is compressed.
    Case c{};
    c.h=1;c.rho=1;
    auto& z=c.cfg;z.openTank=z.shift=z.regular=z.tensor=z.confirm=true;
    z.width=12;z.height=14;z.cap=.01;z.lambda=.005;
    c.cloud.segments.push_back({0,0,0,14});
    for(int i=0;i<14;++i)c.cloud.walls.push_back({0,i+.5,-1,0,1,0});
    Result initial{};
    for(int j=0;j<17;++j){
        initial.x.push_back(.6);initial.y.push_back(.5+.75*j);
    }
    for(int i=0;i<8;++i)for(int j=0;j<13;++j){
        initial.x.push_back(1.9+i);initial.y.push_back(.5+j);
    }
    int n=int(initial.x.size());
    initial.surface.assign(n,0);initial.splash.assign(n,0);
    initial.u.assign(n,0);initial.v.assign(n,0);c.cloud.area.assign(n,1);
    Result locked=initial;redistribute(c,locked);
    z.unilateral=z.protectWall=true;
    Result released=initial;redistribute(c,released);
    int count=0;
    for(int i=0;i<17;++i){
        if(locked.x[i]!=initial.x[i]||released.x[i]<initial.x[i])throw Error(6,"wall cone violation");
        count+=released.x[i]>initial.x[i];
    }
    if(!count||count==17||released.shiftMax>z.cap+1.e-12||released.shiftEnergy!=0)
        throw Error(6,"compressed layer did not separate locally");
}
inline void test_remap(){
    // Five displaced points with unequal area and one untouched point.
    const Vec x{.1,.4,.8,1.,1.1,2.},y{.4,.2,.6,.5,.7,.4},m{1,.8,.9,1.3,.7,1.};
    const Vec u{.6,-.7,.1,.9,1.1,.4},v{-.1,.9,.4,.1,-.2,.1};
    Vec X=x,Y=y,A=u,B=v;
    for(int i=0;i<5;++i){
        X[i]+=.003;Y[i]+=.0005;
        A[i]+=.003*i;B[i]-=.002;
    }
    D dx(x),dy(y),dm(m),du(u),dv(v),px(X),py(Y);
    for(Remap mode:{Remap::Momentum,Remap::Kinetic,Remap::Mechanical}){
        D a(A),b(B);
        RemapData q{6,dx.p,dy.p,du.p,dv.p,dm.p,px.p,py.p,a.p,b.p};
        if(!remap_velocity(q,mode,0,-9.81))throw Error(6,"unexpected remap refusal");
        Vec V=b.host(),U=a.host();
        double mx=0,my=0,L=0,K=0,W=0;
        for(int i=0;i<6;++i){
            mx+=m[i]*(U[i]-u[i]);my+=m[i]*(V[i]-v[i]);
            L+=m[i]*(X[i]*V[i]-Y[i]*U[i]-x[i]*v[i]+y[i]*u[i]);
            K+=.5*m[i]*(U[i]*U[i]+V[i]*V[i]-u[i]*u[i]-v[i]*v[i]);
            W+=9.81*m[i]*(Y[i]-y[i]);
        }
        if(!(U.back()==u.back()&&V.back()==v.back()&&std::hypot(mx,my)<1.e-12&&
             (mode==Remap::Momentum||(fabs(L)<1.e-12&&
              fabs(K+(mode==Remap::Mechanical?W:0.))<1.e-12))))
            throw Error(6,"velocity remap invariant");
    }
    D zero(Vec(6,0.)),a(A),b(B);
    RemapData rest{6,dx.p,dy.p,zero.p,zero.p,dm.p,px.p,py.p,a.p,b.p};
    if(remap_velocity(rest,Remap::Mechanical,0,-9.81))
        throw Error(6,"stationary cloud cannot fund potential energy increase");
}
inline void test_wall_model(){
    // The new normal constraint is local; test the same clearance in
    // arbitrarily rotated frames without using a tank axis or face index.
    Vec x,y;
    std::vector<Wall> walls;
    Ind ptr,idx;
    for(int i=0;i<8;++i){
        double t=.47*i,dx=std::cos(t),dy=std::sin(t);
        x.push_back(0);y.push_back(0);
        double gap=i%2?.505:.4;
        walls.push_back({dx*gap,dy*gap,dx,dy,1.,0});
        ptr.push_back(i);idx.push_back(i+8);
    }
    ptr.push_back(8);
    for(auto w:walls){x.push_back(w.x);y.push_back(w.y);}
    D X(x),Y(y);I off(ptr),col(idx),status(8);
    Buffer<Wall> sample(walls);
    Stencil st{{8,16,X.p,Y.p,nullptr,0},sample.p,off.p,col.p,1.,3.1,3.8};
    auto fail=status.p;
    each(8,LS_FOR(int i){
        auto w=st.wall[i];
        double a=.01*w.nx-.003*w.ny,b=.01*w.ny+.003*w.nx;
        project_clearance(st,i,a,b);
        fail[i]=!(fabs(a*w.nx+b*w.ny-(i%2?.005:0.))<1e-12&&fabs(b*w.nx-a*w.ny-.003)<1e-12);
        a=-.01*w.nx;b=-.01*w.ny;
        project_clearance(st,i,a,b);
        if(!(fabs(a*w.nx+b*w.ny+.01)<1e-12))fail[i]=2;
    });
    check_status(status,"wall clearance");
}
// Relabel the very same downward neighbor as a dry wall sample. No
// detector may change its decision; the exposed upper edge stays open.
inline void test_surface(){
    D x(Vec{0.,1.,0.,-1.,0.}),y(Vec{0.,0.,1.,0.,-1.});
    I idx(Ind{1,2,3,4}),ptr(Ind{0,4}),dry(Ind{0}),flags(1);
    Buffer<Wall> wall(std::vector<Wall>{{0.,-1.,0.,-1.,1.,0}});
    Stencil all{{5,5,x.p,y.p,nullptr,0},nullptr,ptr.p,idx.p,1.,3.1,3.8};
    auto mixed=all;
    mixed.q.fluid=4;mixed.wall=wall.p;mixed.wet=dry.p;
    I edge(Ind{1,3,4});auto top=mixed;
    I fewer(Ind{0,3});
    top.off=fewer.p;top.idx=edge.p;
    auto fail=flags.p;
    auto dirs=directions();
    each(1,LS_FOR(int i){
        LightScreen screen{};
        screen.cover(30,329); // One 60-degree gap spanning zero
        auto a=screen.evaluate(360,15.,60.);
        auto b=screen.evaluate(360,15.,55.);
        LightScreen many{};
        many.cover(0,99);many.cover(115,169);many.cover(220,345);
        auto c=many.evaluate(360,15.,60.); // 15 + 50 count, 14 discarded
        LightScreen tight{};
        tight.add(0.,.2,.2,.5,360);
        auto d=tight.evaluate(360,15.,60.);
        fail[i]=a.surface||a.open!=60||!b.surface||fabs(b.nx-1)>1.e-12||
                !c.surface||c.open!=65||c.nx!=0||c.ny!=0||d.open!=180;
    });
    check_status(flags,"light screen");
    for(auto name:{"count","cone","disk","sector","shibata"}){
        Settings z{};
        z.scanRadius=1.3;z.coneAngle=55.;z.countRatio=.9;z.diskRun=2;
        // Four cardinal half-radius neighbors leave 4 x 30 degree openings.
        z.lightAngle=120.;
        configure_surface(z,name,3.8);
        each(1,LS_FOR(int i){
            auto fluid=scan_surface(all,i,z,dirs);
            auto withWall=scan_surface(mixed,i,z,dirs);
            auto exposed=scan_surface(top,i,z,dirs);
            fail[i]=fluid.surface||withWall.surface||!exposed.surface||fluid.open!=withWall.open;
        });
        check_status(flags,name);
    }
}
inline void test_shift_controls(){
    I errors(1);auto flag=errors.p;
    D x(Vec{0.,-.6,.6}),y(Vec{0.,0.,0.});
    I ptr(Ind{0,2,4,6}),idx(Ind{1,2,0,2,0,1});
    Stencil st{{3,3,x.p,y.p,nullptr,0},nullptr,ptr.p,idx.p,1.,3.1,3.8};
    each(1,LS_FOR(int i){
        PairDemand a{},b{};
        a.add(.6,0,-.08,.02,1.,1.,1.);
        b.add(-.6,0,.08,-.02,1.,1.,1.);
        bool ok=fabs(a.x-.04)<1.e-12&&fabs(a.x+b.x)<1.e-12&&a.limit(1.,1.,.01,.03)==.03;
        ok=ok&&volume_source(1.2,false,false)<0&&volume_source(1.2,false,true)==0
             &&volume_source(.95,true,false)==0&&volume_source(.8,true,false)>0;
        Settings z{};
        double dx=0,dy=0;
        ok=ok&&add_slide(st,i,a,1.,.01,false,0,0,false,false,z,dx,dy)&&dy>0&&dx==0;
        dx=.01;dy=0;
        ok=ok&&!add_slide(st,i,a,1.,.01,false,0,0,false,false,z,dx,dy);
        a.vt=0;dx=0;
        flag[i]=!(ok&&!add_slide(st,i,a,1.,.01,false,0,0,false,false,z,dx,dy));
    });
    check_status(errors,"shift demand and slide budget");
    I mask(Ind{0,0,0});D dx(3),dy(3);
    auto solve=volume_gradient(st,mask.p,.1,dx.p,dy.p,nullptr);
    auto u=dx.host(),v=dy.host();
    if(solve.residual>solve.tolerance||!(u[1]<0&&u[2]>0)||fabs(u[1]+u[2])>1.e-10||
       fabs(u[0])>1.e-10||v[0]!=0||v[1]!=0||v[2]!=0)
        throw Error(4,"volume shift symmetry");
}
void self_test(){
    test_shift_controls();
    test_surface();
    test_wall_model();
    test_remap();
    test_tensor_shift();
    test_splash();
    test_pair();
    test_cloud(false,false);
    test_cloud(true,false);
    test_cloud(true,true);
    test_cloud(true,false,true);
    I flag(1); auto f=flag.p;
    each(1,LS_FOR(int){
        Fit<5> singular{};
        for(int i=1;i<=8;++i){
            double row[5]={double(i),0.,double(i*i),0.,0.};
            singular.add(row,1.);
        }
        f[0]=singular.factor();
    });
    if(flag.at(0))throw Error(4,"rank failure was missed");
    // A nonsymmetric matrix with known solution [1,-2,3].
    I row(Ind{0,2,5,7}),col(Ind{0,1,0,1,2,1,2});
    D val(Vec{4,1,-1,5,1,2,3}),rhs(Vec{2,-8,5}),sol(Vec(3,0.));
    CsrView A{3,7,row.p,col.p,val.p};
    Native solver;
    solver.solve(A,rhs.p,sol.p,{});
    auto x=sol.host();
    if(std::abs(x[0]-1)+std::abs(x[1]+2)+std::abs(x[2]-3)>1e-9)
        throw Error(5,"nonsymmetric solve failed");
    if(solver.solve(A,rhs.p,sol.p,{}).iterations!=0)throw Error(5,"warm start failed");
    D zero(Vec(3,0.));
    bool refused=false;
    try{solver.solve(A,rhs.p,zero.p,{1e-12,1e-14,1,1});}
    catch(const Error& e){refused=e.code==5;}
    if(!refused)throw Error(5,"iteration limit not enforced");
}
}
