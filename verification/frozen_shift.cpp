// Replay a fixed initial cloud without integrating the flow. Each invocation
// uses the production redistribution routine, zero velocity and frozen labels.
// ARC directions are still recomputed internally on each new configuration.
#include "dynamic.hpp"
#include <iostream>
#include <iomanip>

int main(int argc,char** argv){
    if(argc!=7){
        std::cerr<<"usage: frozen_shift CASE_DIR DP MODE WALL GAIN ITERATIONS < points.txt\n";
        return 2;
    }
    using namespace ls;
    auto c=load_case(argv[1],"dam_break",std::stod(argv[2]),.0005);
    auto& z=c.cfg;
    std::string mode=argv[3],wall=argv[4];
    int iterations=std::stoi(argv[6]);
    z.splash=z.shift=z.regular=true;
    z.tensor=mode=="tensor";
    z.protectWall=wall=="guarded";
    z.unilateral=z.protectWall||wall=="unilateral";
    z.tensorGain=std::stod(argv[5]);
    if((!z.tensor&&mode!="regular")||(!z.unilateral&&wall!="locked")||
       !(z.tensorGain>=0&&z.tensorGain<=.2)||iterations<=0)return 2;
    Result r{};
    int n=int(c.cloud.x.size());
    r.x.resize(n);r.y.resize(n);r.surface.resize(n);r.splash.resize(n);
    r.u.assign(n,0);r.v.assign(n,0);
    for(int i=0;i<n;++i){
        int id;
        if(!(std::cin>>id>>r.x[i]>>r.y[i]>>r.surface[i]>>r.splash[i])||id!=i)return 3;
    }
    std::cout<<std::setprecision(17);
    for(int it=0;it<=iterations;++it){
        if(it){
            redistribute(c,r);
            if(r.shiftMax>z.cap*c.h+1.e-12||r.shiftEnergy!=0)return 4;
        }
        if(it==0||it==1||it%20==0||it==iterations)
            for(int i=0;i<n;++i)std::cout<<it<<" "<<r.x[i]<<" "<<r.y[i]<<"\n";
    }
}
