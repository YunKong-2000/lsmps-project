// CPU replay of the last accepted cloud at a rejected predictor dt.
// Reads x y u v in ID order and emits the cloud and the actual pressure rows.
#include "dynamic.hpp"
#include <iostream>
#include <iomanip>

int main(int argc,char** argv){
    using namespace ls;
    if(argc!=10)return 2;
    Case c=load_case(argv[1],"dam_break",std::stod(argv[2]),.0005);
    c.dt=std::stod(argv[3]);
    int id=std::stoi(argv[4]);
    auto& z=c.cfg;
    z.dynamic=z.splash=true;
    z.scanRadius=std::stod(argv[5]);z.lightRadius=std::stod(argv[6]);
    z.lightBins=std::stoi(argv[7]);z.lightGap=std::stod(argv[8]);z.lightAngle=std::stod(argv[9]);
    configure_surface(z,"shibata",c.expanded);
    auto& f=c.cloud;
    int n=int(f.x.size());
    if(id<0||id>=n)return 2;
    for(int i=0;i<n;++i)if(!(std::cin>>f.x[i]>>f.y[i]>>f.u[i]>>f.v[i]))return 3;
    Vec x=f.x,y=f.y;
    add_viscosity(c,f.u.data(),f.v.data());
    Points tank{n,n,x.data(),y.data(),f.segments.data(),int(f.segments.size())};
    for(int i=0;i<n;++i){
        x[i]+=c.dt*(f.u[i]+c.dt*c.gx);y[i]+=c.dt*(f.v[i]+c.dt*c.gy);
        constrain(tank,c.h,f.x[i],f.y[i],x[i],y[i]);
    }
    Geometry geom(c,x,y);
    auto st=geom.stencil;
    Ind spray(n);
    classify_splash(st,spray.data());
    st.splash=spray.data();
    wet_samples(st,geom.wet.p);
    auto tag=light_surface(st,id,z);
    std::cout<<std::setprecision(17);
    std::cout<<tag.open<<' '<<tag.surface<<' '<<spray[id]<<' '<<x[id]<<' '<<y[id]<<"\n";
    for(int k=st.off[id];k<st.off[id+1];++k){
        int j=st.idx[k];
        if(st.detached(j))continue;
        double b[5]{},w=st.observation(id,j,c.expanded,true,b);
        std::cout<<j<<' '<<(j>=n)<<' '<<(st.q.x[j]-x[id])/c.h<<' '<<(st.q.y[j]-y[id])/c.h<<' '<<w;
        for(double a:b)std::cout<<' '<<a;
        std::cout<<"\n";
    }
}
