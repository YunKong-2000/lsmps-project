// Export exact linear factors, not a finite-difference Jacobian.
// Only for the fixed, non-clipped hydrostatic operator on the host.
#include "engine.hpp"
#include <iostream>
#include <iomanip>
#include <fstream>
using namespace ls;

int main(int argc,char** argv){
    if(argc!=5)return 2;
    int side=std::stoi(argv[2]);
    if(side<6||side>40)return 2;
    auto c=load_case(argv[1],"hydrostatic",1./side,.005);
    c.gx=c.gy=0;c.dt=.005;
    auto& z=c.cfg;auto& f=c.cloud;
    z.dynamic=z.splash=z.trace=true;z.filter=z.nu=0;
    configure_surface(z,"verified",c.expanded);
    double jitter=std::stod(argv[3]);
    int n=int(f.x.size()),nw=int(f.walls.size()),nt=n+nw;
    for(int i=0;i<n;i++){
        f.x[i]+=jitter*c.h*sin(3.19*i+.4);
        f.y[i]+=jitter*c.h*cos(5.13*i+.8);
    }
    auto solver=make_native();
    auto base=project(c,true,solver.get());
    Geometry geom(c,base.xp,base.yp);
    Stencil st=geom.stencil;
    st.splash=base.splash.data();
    wet_samples(st,geom.wet.p);
    if(base.neighbor!=geom.adj.index.host()||base.offset!=geom.adj.offset.host()||z.rough)
        throw Error(7,"geometry or trace not linear");
    int m=int(base.ptr.size())-1;
    Ind again(n);
    for(int i=0;i<n;i++){
        Fit<5> fp{},fd{};
        again[i]=base.risk[i]||!st.factor(i,st.base,true,fp)||!st.factor(i,st.base,false,fd);
    }
    if(std::accumulate(again.begin(),again.end(),0)!=base.expanded)throw Error(7,"support mismatch");
    ConstraintData cc(st,int(base.neighbor.size()),base.surface.data(),again.data(),z.wallWeight,true);
    auto C=cc.view(st);
    std::ofstream file;
    file.exceptions(std::ios::badbit|std::ios::failbit);
    file.open(argv[4],std::ios::binary);
    int dims[]={n,nw,m};
    file.write(reinterpret_cast<const char*>(dims),sizeof(dims));
    auto put=[&](const Vec& v){file.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(double));};
    put(f.x);put(f.y);
    Vec ids;
    for(int i=0;i<n;i++)if(!base.surface[i])ids.push_back(i);
    put(ids);
    // Positive diagonal A=-L_f, G_f, G_w and L_w.
    Vec A(m*m),G(2*n*m),H(2*n*nw),L(m*nw);
    for(int i=0;i<n;++i){
        int row=base.row[i];
        if(row>=0)for(int k=base.ptr[row];k<base.ptr[row+1];k++)A[m*row+base.col[k]]=base.val[k];
        for(int k=base.offset[i];k<base.offset[i+1];k++){
            int j=base.neighbor[k];
            for(int a=0;a<2;a++){
                double g=a?base.wy[k]:base.wx[k];
                int t=i+a*n;
                if(j<n){
                    if(row>=0)G[t*m+row]-=g;
                    if(base.row[j]>=0)G[t*m+base.row[j]]+=g;
                }else H[t*nw+j-n]=g;
            }
            if(row>=0&&j>=n)L[row*nw+j-n]=base.beta[k];
        }
    }
    put(A);put(G);put(H);put(L);
    // One exact basis action per column of C and each joint source.
    Vec u(nt),v(nt),cx(nt),edge(m),aff(m);
    for(int j=0;j<2*n;++j){
        if(j){if(j<=n)u[j-1]=0.;else v[j-n-1]=0.;}
        if(j<n)u[j]=1.;else v[j-n]=1.;
        C.apply(u.data(),v.data(),cx.data());
        put(cx);
        for(int i=0;i<n;i++)if(base.row[i]>=0){
            int k=base.row[i];
            if(!has_solid(st,i)){edge[k]=aff[k]=cx[i];continue;}
            edge[k]=joint_source(st,i,base.beta.data(),u.data(),v.data(),WallDivergence::Edge).net;
            aff[k]=joint_source(st,i,base.beta.data(),u.data(),v.data(),WallDivergence::Affine).net;
        }
        put(edge);put(aff);
    }
    // Independent production actions on two test vectors and their sum.
    auto x=f.x,y=f.y;
    z.trace=false;
    for(int test=0;test<3;test++){
        for(int i=0;i<n;i++){
            f.u[i]=.001*((test!=1?sin(7.12*i+.17):0)+(test?cos(.19*i):0));
            f.v[i]=.001*((test!=1?cos(3.71*i+.31):0)+(test?sin(.17*i):0));
            f.x[i]=x[i]-c.dt*f.u[i];f.y[i]=y[i]-c.dt*f.v[i];
        }
        put(f.u);put(f.v);
        for(int cfg=0;cfg<7;cfg++){
            z.wallDiv=cfg==1||cfg==4?WallDivergence::Edge:
                      cfg==2||cfg==5?WallDivergence::Affine:WallDivergence::Independent;
            z.projectionIters=cfg>=3&&cfg<=5?16:0;
            z.adjointIters=cfg==6?4096:0;
            auto r=project(c,false,solver.get());
            if(r.contacts||r.surface!=base.surface||r.order!=base.order)throw Error(7,"mask or stencil changed");
            put(r.u);put(r.v);
        }
    }
    std::cout<<side<<" "<<jitter<<" "<<m<<" "<<base.expanded<<"\n";
}
