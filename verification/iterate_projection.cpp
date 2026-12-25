// A finite CR budget is input-dependent. Apply the actual nonlinear
// velocity update to prescribed perturbations without moving the cloud.
#include "engine.hpp"
#include <iostream>
using namespace ls;
int main(int argc,char** argv){
    if(argc!=2)return 2;
    auto c=load_case(argv[1],"hydrostatic",1./32,.005);
    c.gx=c.gy=0;c.dt=.005;
    auto& z=c.cfg;
    z.dynamic=z.splash=true;z.filter=z.nu=0;
    configure_surface(z,"verified",c.expanded);
    auto& f=c.cloud;
    Vec x=f.x,y=f.y;
    int n=int(x.size());
    auto solver=make_native();
    std::string name;
    std::cout<<std::setprecision(17)<<"name,step,pressure_gain,repair_gain,gain,log_product,energy_diff,orthogonal_error,iterations,relative_residual\n";
    auto rms=[&](const Vec& u,const Vec& v){
        double a=0;
        for(int i=0;i<n;++i)a+=u[i]*u[i]+v[i]*v[i];
        return sqrt(a/n);
    };
    int mode;
    while(std::cin>>name>>mode>>z.projectionIters>>z.adjointIters){
        z.wallDiv=static_cast<WallDivergence>(mode);
        for(auto* field:{&f.u,&f.v})for(double& a:*field)if(!(std::cin>>a))return 3;
        double logGain=0;
        for(int k=1;k<=180;k++){
            double s=.001/rms(f.u,f.v);
            for(int i=0;i<n;i++){
                f.u[i]*=s;f.v[i]*=s;
                f.x[i]=x[i]-c.dt*f.u[i];f.y[i]=y[i]-c.dt*f.v[i];
            }
            auto r=project(c,false,solver.get());
            if(r.contacts||r.surface!=f.surface)throw Error(6,"moving mask or contact");
            for(int i=0;i<n;++i)
                if(hypot(r.xp[i]-x[i],r.yp[i]-y[i])>1.e-12)throw Error(6,"geometry changed");
            double gain=rms(r.u,r.v)/.001;
            double pg=sqrt(r.projectedKE/r.predictorKE);
            logGain+=std::log(gain);
            std::cout<<name<<','<<k<<','<<pg<<','<<gain/pg<<','<<gain<<','<<logGain<<','
                     <<r.projectedKE-r.predictorKE<<','<<r.projectedKE+r.correctionKE-r.predictorKE
                     <<','<<r.report.iterations<<','<<r.report.residual/std::max(1.e-30,r.report.initial)<<"\n";
            f.u.swap(r.u);f.v.swap(r.v);
        }
    }
}
