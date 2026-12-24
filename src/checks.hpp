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
    st.wet=nullptr;
    D gx(col.size()),gy(col.size()),lap(col.size());
    auto a=gx.p,b=gy.p,l=lap.p;
    I flag(fluid);
    auto status=flag.p;
    each(fluid,LS_FOR(int i){status[i]=!st.weights(i,3.1,a,b,l);});
    check_status(flag,"polynomial test");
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
void self_test(){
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
