// Compare all velocity policies starting from the identical cloud.
// Neither a PPE nor a physical time integration is done in this executable.
#include "dynamic.hpp"
#include <iomanip>
#include <iostream>
using namespace ls;

int main(int argc,char** argv){
    if(argc!=3)return 2;
    Case c=load_case(argv[1],"dam_break",std::stod(argv[2]),.0005);
    Settings& z=c.cfg;
    z.dynamic=z.shift=z.regular=z.tensor=z.unilateral=z.protectWall=z.splash=true;
    z.tensorGain=.005;
    int n=int(c.cloud.x.size());
    Result initial;
    initial.x.resize(n);initial.y.resize(n);initial.u.resize(n);initial.v.resize(n);
    initial.splash.resize(n);initial.surface.resize(n);
    for(int i=0;i<n;++i){
        int id;
        if(!(std::cin>>id>>initial.x[i]>>initial.y[i]>>initial.u[i]>>initial.v[i]
            >>initial.surface[i]>>initial.splash[i])||id!=i)return 3;
    }
    std::cout<<std::setprecision(17);
    for(auto policy:{Remap::None,Remap::Taylor,Remap::Momentum,Remap::Kinetic,Remap::Mechanical}){
        z.remap=policy;
        for(double tau:{0.,.0005})for(int count:{1,2,4}){
            if(policy!=Remap::Mechanical&&(count!=1||tau!=0.))continue;
            c.dt=.0005/count;
            z.shiftTime=tau;
            auto a=initial;
            for(int j=0;j<count;++j){
                a.shiftPath=a.shiftEnergy=a.shiftPotential=a.shiftL=0;
                a.shiftRejected=false;
                redistribute(c,a);
                for(int i=0;i<n;++i)std::cout<<static_cast<int>(policy)<<" "<<tau<<" "<<count<<" "<<j+1
                    <<" "<<a.shiftRejected<<" "<<a.x[i]<<" "<<a.y[i]<<" "<<a.u[i]<<" "<<a.v[i]<<"\n";
            }
        }
    }
}
