// Host-only frozen counterfactuals. No override is compiled into the solver.
#include "pressure_archive.hpp"
#include <iostream>
#include <iomanip>
#include <fstream>
#include <algorithm>
#include <cmath>
namespace ls::replay {
const Frame *a,*prev;
std::string mode;
int focus=-1,wallIndex=-1;
Ind oldWet,wet,expanded;
Vec laggedD;
bool sourceStudy=false;
void predictor(double* x,double* y,double* u,double* v){
    for(size_t i=0;i<a->x.size();i++){
        x[i]=a->x[i];y[i]=a->y[i];u[i]=a->u[i];v[i]=a->v[i];
        if(mode=="no_remap"){
            u[i]-=prev->U[i]-prev->bu[i];v[i]-=prev->V[i]-prev->bv[i];
        }
        if(mode=="no_repair"){
            u[i]-=prev->du[i];v[i]-=prev->dv[i];
        }
    }
}
void support(int* w,int* detached){
    if(!std::equal(a->splash.begin(),a->splash.end(),detached))throw Error(7,"splash disagreement");
    wet.assign(w,w+a->q.size());
    if(mode=="one_wet")w[wallIndex]=oldWet[wallIndex];
    if(mode=="lag_l"||mode=="wet"||mode=="wall"||mode=="joint")std::copy(oldWet.begin(),oldWet.end(),w);
}
int surface(int i){
    if(mode=="one_label"&&i==focus&&!prev->splash[i])return prev->fs[i];
    if((mode=="labels"||mode=="joint")&&!prev->splash[i])return prev->fs[i];
    return a->fs[i];
}
void sources(double* d,double* q,const int* mask,const int* again){
    expanded.assign(again,again+a->p.size());
    // Use the old wet set to evaluate D at the current geometry, then
    // inject just that source into the unmodified current pressure matrix.
    if(sourceStudy && mode=="wet")laggedD.assign(d,d+a->p.size());
    if(mode=="lag_d"){
        if(laggedD.size()!=a->p.size())throw Error(7,"missing source for controlled replay");
        std::copy(laggedD.begin(),laggedD.end(),d);
    }
    for(size_t j=0;j<a->q.size();++j){
        // Hold normal predictor velocity (not the dt-scaled Neumann datum).
        if(mode=="flux"||mode=="wall"||mode=="joint")q[j]=prev->q[j]*prev->dt/a->dt;
        else if(mode=="zero_q")q[j]=0;
        else if(mode!="no_remap"&&mode!="no_repair")q[j]=a->q[j];
    }
    for(size_t i=0;i<a->p.size();++i)if(!mask[i]){
        if(mode=="lag_l")d[i]=a->d[i];
        if(mode=="defect")d[i]+=a->dp[i];
        // Diagnostic subtraction only on common pressure rows, by stable ID.
        if(!prev->fs[i]){
            if(mode=="carry")d[i]-=prev->dr[i];
            if(mode=="raw_carry")d[i]-=prev->dp[i];
            if(mode=="contact")d[i]-=prev->da[i]-prev->dr[i];
        }
    }
}
}
#define LSMPS_PRESSURE_REPLAY
#include "engine.hpp"

namespace ls::replay {
Ind mask_at(const Case& c,const Frame& f){
    Geometry g(c,f.x,f.y);
    Stencil st=g.stencil;
    st.splash=f.splash.data();
    wet_samples(st,g.wet.p);
    return g.wet.host();
}
double rms(const Vec& v,const Ind& surface){
    double s=0;int m=0;
    for(size_t i=0;i<v.size();i++)if(!surface[i]){s+=v[i]*v[i];++m;}
    return sqrt(s/m);
}
double maxdiff(const Vec& p,const Vec& q){
    double err=0;
    for(size_t i=0;i<p.size();++i)err=fmax(err,fabs(p[i]-q[i]));
    return err;
}

// Split the measured D(u^p) into fluid and Neumann L-DG terms, the
// nonlinearity of the bounded wall trace, and the algebraic PPE residual.
void detail(const Case& c,const Result& r,const Ind& ids,std::ostream& log){
    int n=int(a->p.size()),nw=int(a->q.size());
    Geometry g(c,a->x,a->y);
    Stencil st=g.stencil;
    st.wet=wet.data();st.splash=a->splash.data();
    Vec px(n+nw),py(n+nw),qx(n+nw),qy(n+nw),L(n),W(n),diag(n),nearP(n);
    double h=c.h,f=a->dt/(c.rho*h);
    for(int i=0;i<n;i++){
        for(int k=r.offset[i];k<r.offset[i+1];++k){
            int j=r.neighbor[k];
            if(j<n){
                double dp=r.pressure[j]-r.pressure[i];
                L[i]+=r.beta[k]*dp*f/h;
                diag[i]+=r.beta[k];nearP[i]+=r.beta[k]*r.pressure[j];
                px[i]-=r.wx[k]*dp*f;py[i]-=r.wy[k]*dp*f;
            }else{
                double v=r.normalFlux[j-n];
                W[i]+=r.beta[k]*v*f/h;
                qx[i]-=r.wx[k]*v*f;qy[i]-=r.wy[k]*v*f;
            }
        }
    }
    auto div=[&](Vec u,Vec v){
        u.resize(n+nw);v.resize(n+nw);
        traces(st,u.data(),v.data(),false,false);
        Vec d(n);
        for(int i=0;i<n;i++)if(!r.surface[i]){
            if(!st.divergence(i,expanded[i]?st.expanded:st.base,u.data(),v.data(),d[i]))
                throw Error(7,"D row unavailable");
        }
        return d;
    };
    Vec dp=div(px,py),dq=div(qx,qy),before=div(a->u,a->v);
    Vec u=a->u,v=a->v;
    for(int i=0;i<n;i++){u[i]+=px[i]+qx[i];v[i]+=py[i]+qy[i];}
    Vec after=div(u,v),def(n),wall(n),nonlin(n),res(n);
    double maxerr=0;
    for(int i=0;i<n;i++)if(!r.surface[i]){
        def[i]=L[i]+dp[i];wall[i]=W[i]+dq[i];
        nonlin[i]=(r.divPressure[i]-after[i])-(r.div[i]-before[i]);
        res[i]=r.div[i]-L[i]-W[i];
        maxerr=fmax(maxerr,fabs(def[i]+wall[i]+nonlin[i]+res[i]-r.divPressure[i]));
    }
    const double probePa=probe(*a,r.pressure,h,c.cfg.width,c.probeDiameter);
    for(int i:ids){
        int fluid=0,walls=0,changed=0,flips=0;
        double dmin=1.e100;
        for(int k=r.offset[i];k<r.offset[i+1];++k){
            int j=r.neighbor[k];
            if(j<n){
                if(!a->splash[j])dmin=fmin(dmin,hypot(a->x[i]-a->x[j],a->y[i]-a->y[j])/h);
                fluid+=r.beta[k]!=0;
                flips+=a->fs[j]!=prev->fs[j];
            }else{
                changed+=wet[j-n]!=oldWet[j-n];walls+=r.beta[k]!=0;
            }
        }
        double scale=r.surface[i]?NAN:h/(f*diag[i]);
        log<<a->step<<','<<i<<','<<a->t<<','<<a->dt<<','<<a->x[i]<<','<<a->y[i]<<','<<a->p[i]
           <<','<<r.surface[i]<<','<<r.order[i]<<','<<r.guard[i]<<','<<expanded[i]<<','<<fluid<<','<<walls
           <<','<<dmin<<','<<flips<<','<<changed<<','<<a->d[i]<<','<<a->dp[i]<<','<<a->dr[i]<<','<<a->da[i]
           <<','<<(r.surface[i]?NAN:def[i])<<','<<(r.surface[i]?NAN:wall[i])<<','<<(r.surface[i]?NAN:nonlin[i])
           <<','<<(r.surface[i]?NAN:res[i])<<','<<-r.div[i]*scale<<','<<W[i]*scale<<','<<nearP[i]*scale*f/h
           <<','<<diag[i]<<','<<probePa<<','<<maxerr<<','<<rms(def,r.surface)<<','<<rms(wall,r.surface)
           <<','<<rms(nonlin,r.surface)<<','<<rms(res,r.surface)<<','<<hypot(prev->U[i]-prev->bu[i],prev->V[i]-prev->bv[i])
           <<','<<hypot(a->du[i],a->dv[i])<<'\n';
    }
}
}
int main(int argc,char** argv){
    using namespace ls;
    using namespace ls::replay;
    if(argc!=5&&argc!=6){std::cerr<<"pressure_replay CASE_DIR DP ARCHIVE OUTPUT_PREFIX [single|wallops|source|paired] < step_ids.txt\n";return 2;}
    try{
        double h=std::stod(argv[2]);
        auto c=load_case(argv[1],"dam_break",h,.0004);
        auto& z=c.cfg;
        z.dynamic=z.splash=z.trace=true;
        z.projectionIters=0;z.filter=z.nu=0;
        int n=int(c.cloud.x.size()),nw=int(c.cloud.walls.size());
        std::ifstream file(argv[3],std::ios::binary);
        file.exceptions(std::ios::failbit|std::ios::badbit);
        char magic[8];std::uint64_t count[2];
        file.read(magic,8);file.read(reinterpret_cast<char*>(count),16);
        if(std::string(magic,8)!="LSMPSP01"||count[0]!=size_t(n)||count[1]!=size_t(nw))return 2;
        std::uint64_t first;
        file.read(reinterpret_cast<char*>(&first),8);
        auto stride=24+152LL*n+8LL*nw;
        std::ofstream out(std::string(argv[4])+".csv"),log(std::string(argv[4])+".detail");
        out.exceptions(std::ios::badbit|std::ios::failbit);log.exceptions(std::ios::badbit|std::ios::failbit);
        out<<std::setprecision(17)<<"step,id,mode,ok,p,p1,div_star_rms,div_pressure_rms,div_local,dp_error,div_error,residual,tolerance\n";
        log<<std::setprecision(17)<<"step,id,t,dt,x,y,p,fs,order,guard,expanded,fluid,wall,dmin_h,neighbor_flips,wet_changes,div_star,div_pressure,div_repair,div_after,LDG_fluid,LDG_wall,trace_nonlinear,algebraic,p_div,p_flux,p_neighbors,diag,p1,balance_error,rms_fluid,rms_wall,rms_trace,rms_algebraic,prior_remap_speed,repair_speed\n";
        std::ofstream rows;
        bool paired=argc==6&&std::string(argv[5])=="paired";
        if(paired||(argc==6&&std::string(argv[5])=="wallops")){
            rows.exceptions(std::ios::badbit|std::ios::failbit);
            rows.open(std::string(argv[4])+".rows");
            rows<<std::setprecision(17)<<"step,id,mode,order,diag,wall_l1,wall_peak,wall_point,div_pa,flux_pa,neighbor_pa,div_change\n";
        }
        auto solver=make_native();
        bool wallops=argc==6&&std::string(argv[5])=="wallops";
        sourceStudy=argc==6&&std::string(argv[5])=="source";
        bool single=argc==6&&!wallops&&!sourceStudy&&!paired;
        if(single&&std::string(argv[5])!="single")return 2;
        std::vector<std::string> modes={"base","wet","flux","wall","labels","joint","no_remap","no_repair",
                                        "defect","carry","raw_carry","contact","zero_q"};
        if(single)modes={"base","one_wet","one_label"};
        if(wallops){
            modes.clear();
            for(std::string method:{"wet","radial","support","combined"})
                for(std::string test:{"base","lag_l","wet"})modes.push_back(method+"_"+test);
        }
        if(paired){
            modes.clear();
            for(std::string method:{"wet","support"})
                for(std::string form:{"independent","edge","affine"})
                    for(std::string test:{"base","wet","zero_q"})
                        modes.push_back(method+"_"+form+"_"+test);
        }
        if(sourceStudy)modes={"base","wet","lag_l","lag_d"};
        int k,num;
        while(std::cin>>k>>num){
            if(k<=int(first)||num<1||num>n)return 3;
            Ind ids(num);
            for(int& i:ids)if(!(std::cin>>i)||i<0||i>=n)return 3;
            if(single){
                int point;
                if(num!=1||!(std::cin>>point)||point<n||point>=n+nw)return 3;
                focus=ids[0];wallIndex=point-n;
            }
            Frame old,now;
            file.seekg(24+stride*(k-1-int(first)));
            old.read(file,n,nw);now.read(file,n,nw);
            if(int(now.step)!=k||int(old.step)!=k-1)return 3;
            a=&now;prev=&old;
            c.dt=a->dt;
            c.cloud.x=old.X;c.cloud.y=old.Y;c.cloud.u=old.U;c.cloud.v=old.V;
            c.cloud.surface=old.fs;c.previousPressure=old.p;
            oldWet=mask_at(c,old);
            laggedD.clear();
            for(const auto& name:modes){
                mode=name;
                if(wallops){
                    auto method=name.substr(0,name.find('_'));
                    mode=name.substr(name.find('_')+1);
                    z.geometricPressure=method=="support"||method=="combined";
                    z.radialPressure=method=="radial"||method=="combined";
                }
                if(paired){
                    auto split=name.find('_'),end=name.find('_',split+1);
                    auto form=name.substr(split+1,end-split-1);
                    z.geometricPressure=name.substr(0,split)=="support";
                    z.wallDiv=form=="affine"?WallDivergence::Affine:
                              form=="edge"?WallDivergence::Edge:WallDivergence::Independent;
                    mode=name.substr(end+1);
                }
                try{
                    auto r=project(c,false,solver.get());
                    double dp=maxdiff(a->p,r.pressure),dd=maxdiff(a->dp,r.divPressure);
                    if(name=="base"||name=="wet_base"||name=="wet_independent_base"){
                        if(dp>.01||dd>.01||r.surface!=a->fs||r.order!=a->order)
                            throw Error(7,"base replay mismatch step "+std::to_string(k)+" Pa "+std::to_string(dp)+" D "+std::to_string(dd));
                        detail(c,r,ids,log);
                    }
                    if(wallops||paired){
                        const auto& div=r.ppeDiv.empty()?r.div:r.ppeDiv;
                        if(r.surface!=a->fs)throw Error(7,"mask changed");
                        for(int i:ids){
                            double diagonal=0,nb=0,wall=0,l1=0,peak=0;
                            int point=-1;
                            if(!r.surface[i])for(int j=r.offset[i];j<r.offset[i+1];++j){
                                double w=r.beta[j];
                                int m=r.neighbor[j];
                                if(m<n){diagonal+=w;nb+=w*r.pressure[m];}
                                else{
                                    wall+=w*r.normalFlux[m-n];l1+=fabs(w);
                                    if(fabs(w)>fabs(peak)){point=m;peak=w;}
                                }
                            }
                            double inv=diagonal>0?1./diagonal:NAN;
                            rows<<k<<','<<i<<','<<name<<','<<r.order[i]<<','<<diagonal<<','<<l1*inv
                                <<','<<peak*inv<<','<<point<<','<<-c.rho*h*h*div[i]*inv/c.dt
                                <<','<<wall*inv<<','<<nb*inv<<','<<div[i]-a->d[i]<<'\n';
                        }
                    }
                    double p1=probe(*a,r.pressure,h,z.width,c.probeDiameter);
                    double ds=rms(r.div,r.surface),dpost=rms(r.divPressure,r.surface);
                    for(int i:ids)
                        out<<k<<','<<i<<','<<name<<",1,"<<r.pressure[i]<<','<<p1<<','<<ds<<','<<dpost<<','
                           <<(r.surface[i]?NAN:r.divPressure[i])<<','<<dp<<','<<dd<<','<<r.report.residual<<','<<r.report.tolerance<<'\n';
                }catch(const Error& e){
                    if(name=="base"||name=="wet_base"||name=="wet_independent_base"||e.code==7)throw;
                    std::cerr<<k<<" "<<name<<" "<<e.what()<<"\n";
                    for(int i:ids)out<<k<<','<<i<<','<<name<<",0,nan,nan,nan,nan,nan,nan,nan,nan,nan\n";
                }
            }
            out.flush();log.flush();
        }
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 4;}
}
