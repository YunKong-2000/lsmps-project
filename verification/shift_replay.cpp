// Host-only diagnostic. Replay the production displacement on a fixed accepted
// geometry or return the auxiliary field alone on a manufactured point cloud.
#include "dynamic.hpp"
#include <iostream>
#include <iomanip>

int main(int argc,char** argv){
    using namespace ls;
    if(argc!=3)return 2;
    std::cout<<std::setprecision(17);
    if(std::string(argv[2])=="potential"){
        int n;double gamma;
        if(!(std::cin>>n>>gamma)||n<1||gamma<0)return 2;
        Case c;c.h=1.;
        Vec x(n),y(n);Ind fs(n);
        for(int i=0;i<n;i++)if(!(std::cin>>x[i]>>y[i]>>fs[i]))return 3;
        Geometry g(c,x,y);
        D dx(n),dy(n);
        auto report=volume_gradient(g.stencil,fs.data(),gamma,dx.p,dy.p,nullptr);
        if(report.residual>report.tolerance)return 4;
        for(int i=0;i<n;i++)std::cout<<dx.p[i]<<" "<<dy.p[i]<<"\n";
        return 0;
    }
    if(std::string(argv[2])!="pair")return 2;
    auto c=load_case(argv[1],"dam_break",.0125,.0005);
    auto& z=c.cfg;
    z.dynamic=z.splash=z.shift=z.regular=z.unilateral=z.protectWall=z.tensor=z.shiftAudit=true;
    z.tensorGain=.005;z.remap=Remap::Kinetic;z.shiftTime=.0005;z.lightAngle=30;
    configure_surface(z,"shibata",c.expanded);
    int step,n=int(c.cloud.x.size());
    while(std::cin>>step>>c.dt){
        Result r;
        r.x.resize(n);r.y.resize(n);r.u.resize(n);r.v.resize(n);r.surface.resize(n);r.splash.resize(n);
        for(int i=0;i<n;i++)
            if(!(std::cin>>r.x[i]>>r.y[i]>>r.u[i]>>r.v[i]>>r.surface[i]>>r.splash[i]))return 3;
        for(std::string tag:{"base","p","s","a","v","pa","pas","pasv","pa2","pa6","pasv25"}){
            auto has=[&](char t){return tag!="base"&&tag.find(t)!=std::string::npos;};
            z.predictShift=has('p');z.slideShift=has('s');
            z.adaptiveCap=has('a')?(tag=="pa2"?.02:tag=="pa6"?.06:.04):0.;
            z.volumeShift=has('v')?(tag=="pasv25"?.25:1.):0.;
            auto a=r;
            redistribute(c,a);
            if(a.shiftRejected)return 5;
            auto move=[&](int i){return hypot(a.x[i]-r.x[i],a.y[i]-r.y[i])/c.h;};
            std::cout<<step<<" "<<tag<<" "<<hypot(a.x[190]-a.x[287],a.y[190]-a.y[287])/c.h
                     <<" "<<move(190)<<" "<<move(287)<<" "<<a.slideSites<<" "<<a.minAfter<<"\n";
        }
    }
}
