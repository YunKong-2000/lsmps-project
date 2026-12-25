// Independent operator checks on known data. Uses production coefficients and
// holds geometry fixed when applying the projection repeatedly.
#include "engine.hpp"
#include <iostream>
#include <iomanip>
using namespace ls;

static void polynomials(const char* cases){
    auto c=load_case(cases,"hydrostatic",1./32,.005);
    auto& f=c.cloud;
    const double h=c.h;
    int n=int(f.x.size());
    for(int i=0;i<n;++i){
        f.x[i]+=.12*h*std::sin(3.19*i+.4);
        f.y[i]+=.12*h*std::cos(5.13*i+.8);
    }
    Geometry g(c,f.x,f.y);
    Stencil st=g.stencil;
    Vec gx(g.adj.index.n),gy(g.adj.index.n),lap(g.adj.index.n);
    auto q=st.q;
    Vec u(q.total),v(q.total);
    for(int field=0;field<4;field++){
        const char* name=field==0?"gradient":field==1?"rotation":field==2?"shear":"translation";
        double target=field==0?.6:0.;
        // Scalar potential x + 2y + .4 x^2 - .1 y^2 + .3 xy
        auto p=[](double x,double y){return x+2*y+.4*x*x-.1*y*y+.3*x*y;};
        for(int i=0;i<q.total;++i){
            double x=q.x[i],y=q.y[i];
            u[i]=field==0?1+.8*x+.3*y:field==1?-y:field==2?y:.7;
            v[i]=field==0?2-.2*y+.3*x:field==1?x:0.;
        }
        for(bool geometry:{false,true}){
            st.wet=geometry?nullptr:g.wet.p;
            for(auto mode:{WallDivergence::Independent,WallDivergence::Edge,WallDivergence::Affine}){
                double maxDiv=0,maxGrad=0,sse=0;
                int rows=0;
                for(int i=0;i<n;i++)if(!f.surface[i]&&has_solid(st,i)){
                    if(!st.weights(i,st.base,gx.data(),gy.data(),lap.data()))throw Error(6,"bad manufactured fit");
                    double flux=0,fluid=0;
                    for(int k=st.off[i];k<st.off[i+1];++k){
                        int j=st.idx[k];
                        if(j<n)fluid+=lap[k]*(p(q.x[j],q.y[j])-p(q.x[i],q.y[i]))/h;
                        else{
                            auto w=st.wall[j-n];
                            flux+=lap[k]*(w.nx*u[j]+w.ny*v[j]);
                        }
                    }
                    double net;
                    if(mode==WallDivergence::Independent){
                        auto velocity=st;velocity.wet=g.wet.p;
                        double d=0;
                        if(!velocity.divergence(i,st.base,u.data(),v.data(),d))throw Error(6,"bad D");
                        net=h*d-flux;
                    }else{
                        auto j=joint_source(st,i,lap.data(),u.data(),v.data(),mode);
                        if(j.fallback)throw Error(6,"unexpected fallback");
                        net=j.net;
                    }
                    double err=(net+flux)/h-target;
                    maxDiv=std::max(maxDiv,std::abs(err));sse+=err*err;rows++;
                    if(field==0)maxGrad=std::max(maxGrad,std::abs(net-fluid)/h);
                }
                std::cout<<name<<','<<geometry<<','<<int(mode)<<','<<rows<<','<<std::sqrt(sse/rows)
                         <<','<<maxDiv<<','<<maxGrad<<"\n";
                if((mode!=WallDivergence::Edge||field==0||field==3)&&!(maxDiv<1.e-8&&maxGrad<1.e-8))
                    throw Error(6,"polynomial reproduction failed");
            }
        }
    }
}

static void growth(const char* cases){
    for(auto mode:{WallDivergence::Independent,WallDivergence::Edge,WallDivergence::Affine}){
        for(int iters:{0,16}){
            auto c=load_case(cases,"hydrostatic",1./32,.005);
            c.gx=c.gy=0;c.dt=.005;
            auto& z=c.cfg;
            z.dynamic=z.splash=true;z.filter=z.nu=0;z.wallDiv=mode;z.projectionIters=iters;
            configure_surface(z,"verified",c.expanded);
            auto& f=c.cloud;
            Vec x=f.x,y=f.y;
            int n=int(x.size());
            for(int i=0;i<n;++i){f.u[i]=sin(7.12*i+.17);f.v[i]=cos(3.71*i+.31);}
            auto solver=make_native();
            auto rms=[&](const Vec& u,const Vec& v){
                double a=0;
                for(int i=0;i<n;++i)a+=u[i]*u[i]+v[i]*v[i];
                return sqrt(a/n);
            };
            double logGain=0;
            for(int k=1;k<=180;k++){
                double s=.01/rms(f.u,f.v);
                for(int i=0;i<n;++i){
                    f.u[i]*=s;f.v[i]*=s;
                    f.x[i]=x[i]-c.dt*f.u[i];f.y[i]=y[i]-c.dt*f.v[i];
                }
                auto r=project(c,false,solver.get());
                if(r.contacts||r.surface!=f.surface)throw Error(6,"moving mask or contact");
                for(int i=0;i<n;++i)
                    if(hypot(r.xp[i]-x[i],r.yp[i]-y[i])>1.e-12)throw Error(6,"geometry changed");
                double factor=rms(r.u,r.v)/.01;
                logGain+=std::log(factor);
                std::cout<<int(mode)<<','<<iters<<','<<k<<','<<factor<<','<<logGain<<"\n";
                f.u.swap(r.u);f.v.swap(r.v);
            }
        }
    }
}
int main(int argc,char** argv){
    if(argc!=3)return 2;
    std::cout<<std::setprecision(17);
    if(std::string(argv[2])=="poly"){
        std::cout<<"field,geometric,mode,n,rms_D,max_D,max_gradient_closure\n";
        polynomials(argv[1]);
    }else if(std::string(argv[2])=="growth"){
        std::cout<<"mode,repair,step,gain,log_product\n";
        growth(argv[1]);
    }else return 2;
}
