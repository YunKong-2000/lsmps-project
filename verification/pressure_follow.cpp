// Two consecutive production steps. No frozen overrides are compiled here.
#include "pressure_archive.hpp"
#include "engine.hpp"
#include <iostream>
namespace ls::replay {
void restore(Case& c,const Frame& f){
    auto& cloud=c.cloud;
    cloud.x=f.X;cloud.y=f.Y;cloud.u=f.U;cloud.v=f.V;
    cloud.splash=f.splash;cloud.surface=f.fs;c.previousPressure=f.p;
}
double error(const Vec& a,const Vec& b){
    double result=0;
    for(size_t i=0;i<a.size();i++)result=std::max(result,std::abs(a[i]-b[i]));
    return result;
}
}
int main(int argc,char** argv){
    using namespace ls;
    using namespace ls::replay;
    if(argc!=4)return 2;
    double h=std::stod(argv[2]);
    auto c=load_case(argv[1],"dam_break",h,.0004);
    auto& z=c.cfg;
    z.dynamic=z.splash=z.tensor=z.regular=z.unilateral=z.protectWall=z.shift=z.shiftAudit=true;
    z.filter=0;z.shiftTime=.0005;z.tensorGain=.005;z.predictShift=true;z.adaptiveCap=.04;
    int n=int(c.cloud.x.size()),nw=int(c.cloud.walls.size());
    std::ifstream file(argv[3],std::ios::binary);
    file.exceptions(std::ios::failbit|std::ios::badbit);
    char magic[8];std::uint64_t count[3];
    file.read(magic,8);file.read(reinterpret_cast<char*>(count),24);
    if(std::string(magic,8)!="LSMPSP01"||count[0]!=size_t(n)||count[1]!=size_t(nw))return 2;
    auto solver=make_native();
    int k,num;
    std::cout<<std::setprecision(17)<<"step,id,mode,p,p1,fs,changed,xp_error,p_error,prev_x_error,prev_v_error\n";
    while(std::cin>>k>>num){
        if(k<int(count[2])+2||num<1||num>n)return 3;
        Ind ids(num);
        for(int& i:ids)if(!(std::cin>>i)||i<0||i>=n)return 3;
        file.seekg(24+(24+152LL*n+8LL*nw)*(k-2-int(count[2])));
        Frame old,prev,now;
        for(auto f:{&old,&prev,&now})f->read(file,n,nw);
        if(int(now.step)!=k)return 3;
        for(std::string mode:{"base","none","taylor","repair0","repair32"}){
            restore(c,old);
            z.projectionIters=mode=="repair0"?0:mode=="repair32"?32:16;
            z.remap=mode=="none"?Remap::None:mode=="taylor"?Remap::Taylor:Remap::Kinetic;
            c.dt=prev.dt;
            try{
                auto r=project(c,false,solver.get());
                redistribute(c,r,solver.get());
                auto& cloud=c.cloud;
                cloud.x=r.x;cloud.y=r.y;cloud.u=r.u;cloud.v=r.v;
                cloud.splash=r.splash;cloud.surface=r.surface;c.previousPressure=r.pressure;
                z.projectionIters=16;c.dt=now.dt;
                auto next=project(c,false,solver.get());
                Frame f;f.x=next.xp;f.y=next.yp;f.splash=next.splash;
                double p1=probe(f,next.pressure,c.h,z.width,c.probeDiameter);
                double dx=std::max(error(r.x,prev.X),error(r.y,prev.Y));
                double dv=std::max(error(r.u,prev.U),error(r.v,prev.V));
                double xp=std::max(error(f.x,now.x),error(f.y,now.y));
                double dp=error(next.pressure,now.p);
                int changed=0;
                for(int i=0;i<n;i++)changed+=next.surface[i]!=now.fs[i];
                for(int i:ids)std::cout<<k<<','<<i<<','<<mode<<','<<next.pressure[i]<<','<<p1<<','<<next.surface[i]
                    <<','<<changed<<','<<xp<<','<<dp<<','<<dx<<','<<dv<<'\n';
            }catch(const Error& e){
                std::cerr<<k<<" "<<mode<<" "<<e.what()<<"\n";
            }
        }
    }
}
