// Host only: export C by actions on canonical basis vectors on a saved dam predictor.
#include "engine.hpp"
#include "pressure_archive.hpp"
#include <iostream>
using namespace ls;
int main(int argc,char** argv){
    if(argc!=6)return 2;
    auto c=load_case(argv[1],"dam_break",std::stod(argv[2]),.0005);
    int n=int(c.cloud.x.size()),nw=int(c.cloud.walls.size()),nt=n+nw;
    if(n>2500)return 2;
    std::ifstream in(argv[3],std::ios::binary);
    in.exceptions(std::ios::failbit|std::ios::badbit);
    char magic[8];std::uint64_t count[3],step=std::stoull(argv[4]);
    in.read(magic,8);in.read(reinterpret_cast<char*>(count),24);
    if(std::string(magic,8)!="LSMPSP01"||count[0]!=size_t(n)||count[1]!=size_t(nw)||step<count[2])return 2;
    in.seekg(24+(24+152LL*n+8LL*nw)*(step-count[2]));
    replay::Frame f;
    f.read(in,n,nw);
    if(f.step!=step)return 2;
    Geometry geom(c,f.x,f.y);
    Stencil st=geom.stencil;
    st.splash=f.splash.data();wet_samples(st,geom.wet.p);
    Vec wx(geom.adj.index.n),wy(wx.size()),lap(wx.size());
    Ind again(n);
    for(int i=0;i<n;i++)if(!f.fs[i]){
        Fit<5> fd{};
        if(!st.weights(i,st.base,wx.data(),wy.data(),lap.data())||!st.factor(i,st.base,false,fd))again[i]=1;
        else{
            auto test=quality(st,i,st.base,wx.data(),wy.data(),lap.data());
            again[i]=test.bias>c.cfg.bias||test.ratio<=c.cfg.ratio;
        }
    }
    ConstraintData data(st,int(lap.size()),f.fs.data(),again.data(),.25,false);
    auto C=data.view(st);
    std::ofstream out(argv[5],std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    auto put=[&](const Vec& v){out.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(double));};
    Vec x(nt),y(nt),q(nt);
    for(int j=0;j<2*n;j++){
        if(j){if(j<=n)x[j-1]=0.;else y[j-n-1]=0.;}
        if(j<n)x[j]=1.;else y[j-n]=1.;
        C.apply(x.data(),y.data(),q.data());put(q);
    }
    SolverContext ctx;
    for(int limit:{64,192,4096}){
        Vec p(n);double line=0;
        auto r=adjoint_pressure(C,limit,f.u.data(),f.v.data(),x.data(),y.data(),p.data(),c.rho,f.dt,line,ctx);
        put(x);put(y);put(p);put(Vec{r.residual,r.tolerance,line,double(r.iterations)});
    }
}
