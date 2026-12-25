#pragma once
#include <set>
#include <sstream>

// Optional dam-break audit. All values are for the same predictor geometry.
// Trace is written before acceptance so numerically rejected steps survive.
namespace ls {
inline std::set<int> parse_list(std::string input){
    std::set<int> values;
    std::istringstream ss(input);
    std::string item;
    while(std::getline(ss,item,',')){
        if(item.empty()||item.find_first_not_of("0123456789")!=std::string::npos)
            throw Error(2,"expected comma-separated nonnegative integers");
        values.insert(std::stoi(item));
    }
    return values;
}
struct ParticleTrace {
    std::ofstream samples,edges;
    std::set<int> ids,steps;
    bool enabled;
    ParticleTrace(const fs::path& path,const Args& args,const Case& c):
        ids(parse_list(args.traceIds)),steps(parse_list(args.traceSteps)),
        enabled(!ids.empty()||!steps.empty()){
        if(!enabled)return;
        if(path.empty()||c.name!="dam_break")throw Error(2,"trace requires a dynamic dam_break output directory");
        if(!ids.empty()&&size_t(*ids.rbegin())>=c.cloud.id.size())throw Error(2,"trace ID outside initial column");
        for(auto* stream:{&samples,&edges}){
            stream->exceptions(std::ios::failbit|std::ios::badbit);
            *stream<<std::setprecision(17);
        }
        samples.open(path/"trace.csv");
        edges.open(path/"edges.csv");
        samples<<"step,retry,t0,t_trial,dt,id,events,x,y,u0,v0,u_star,v_star,u_project,v_project,u_final,v_final,surface,prior_surface,candidate,arc_bits,risk,mode,predictor_guard,wall_dv,neighbors,wall_flux_rows,dmin_h,bias,lap_ratio,div_star,div_corrected,p_pa,p_old_pa,diag,reentry_diag,source_div_pa,source_flux_pa,source_bulk_pa,neighbor_pa,row_residual_pa,accel_x,accel_y,iterations,true_residual,tolerance,repair_du,repair_dv,div_pressure,div_repair,splash_size,fit_status,operator_mask,local_du,local_dv,ddc_scale,smooth_du,smooth_dv\n";
        edges<<"step,retry,id,kind,neighbor,x,y,dist_h,surface,mode,pressure_or_hq_pa,lap_weight,gx_weight,gy_weight,lap_contribution_pa,accel_x,accel_y\n";
    }
    void record(int step,int retry,double time,const Case& c,const Result& r){
        if(!enabled)return;
        const auto& f=c.cloud;
        int n=int(f.x.size()),hi=0,lo=0,speed=0,div=0,jump=0;
        auto delta=[&](int i){return std::abs(r.pressure[i]-(c.previousPressure.empty()?0:c.previousPressure[i]));};
        for(int i=1;i<n;++i){
            if(r.pressure[i]>r.pressure[hi])hi=i;
            if(r.pressure[i]<r.pressure[lo])lo=i;
            if(std::hypot(r.u[i],r.v[i])>std::hypot(r.u[speed],r.v[speed]))speed=i;
            if(std::abs(r.divAfter[i])>std::abs(r.divAfter[div]))div=i;
            if(delta(i)>delta(jump))jump=i;
        }
        for(int i=0;i<n;++i){
            int bits=(i==hi)+2*(i==lo)+4*(i==speed)+8*(i==div)+16*(i==jump)+32*(r.surface[i]!=f.surface[i]);
            if(!bits&&!ids.count(int(f.id[i])))continue;
            int count=0,wallCount=0;
            double nearest=1e300,ax=0,ay=0,diagonal=0,sum=0,flux=0;
            for(int k=r.offset[i];k<r.offset[i+1];++k){
                int j=r.neighbor[k];
                bool wall=j>=n;
                double x=wall?f.walls[j-n].x:r.xp[j],y=wall?f.walls[j-n].y:r.yp[j];
                double dist=std::hypot(x-r.xp[i],y-r.yp[i])/c.h;
                if(!wall)nearest=std::min(nearest,dist);
                double a=r.wx[k],b=r.wy[k],l=r.beta[k];
                if(a==0&&b==0&&l==0)continue;
                double value=wall?r.normalFlux[j-n]:r.pressure[j];
                double diff=wall?value:value-r.pressure[i];
                double fx=-a*diff/(c.h*c.rho),fy=-b*diff/(c.h*c.rho);
                ax+=fx;ay+=fy;
                if(wall){++wallCount;flux+=l*value;}
                else{++count;diagonal+=l;sum+=l*value;}
                if(steps.count(step)){
                    edges<<step<<','<<retry<<','<<f.id[i]<<','<<(wall?"wall":"fluid")<<','
                         <<(wall?j-n:f.id[j])<<','<<x<<','<<y<<','<<dist<<','<<(wall?-1:r.surface[j])
                         <<','<<(wall?-1:r.order[j])<<','<<value<<','<<l<<','<<a<<','<<b<<','<<l*diff
                         <<','<<fx<<','<<fy<<'\n';
                }
            }
            double source=-c.h*c.h*c.rho/c.dt*(r.ppeDiv.empty()?r.div[i]:r.ppeDiv[i]);
            double residual=diagonal*r.pressure[i]-source-flux-sum;
            if(r.surface[i])diagonal=source=flux=sum=residual=0;
            samples<<step<<','<<retry<<','<<time<<','<<time+c.dt<<','<<c.dt<<','<<f.id[i]<<','<<bits
                   <<','<<r.xp[i]<<','<<r.yp[i]<<','<<f.u[i]<<','<<f.v[i]<<','<<r.up[i]<<','<<r.vp[i]
                   <<','<<r.projectU[i]<<','<<r.projectV[i]<<','<<r.u[i]<<','<<r.v[i]
                   <<','<<r.surface[i]<<','<<f.surface[i]<<','<<r.provisional[i]<<','<<r.arcs[i]
                   <<','<<r.risk[i]<<','<<r.order[i]<<','<<r.guard[i]<<','<<r.wallDV[i]
                   <<','<<count<<','<<wallCount<<','<<nearest<<','<<r.bias[i]<<','<<r.ratio[i]
                   <<','<<r.div[i]<<','<<r.divAfter[i]<<','<<r.pressure[i]<<','
                   <<(c.previousPressure.empty()?0:c.previousPressure[i])<<','<<diagonal<<','<<0<<','<<source<<','
                   <<flux<<','<<0<<','<<sum<<','<<residual<<','<<ax<<','<<ay<<','<<r.report.iterations
                   <<','<<r.report.residual<<','<<r.report.tolerance<<','<<r.deltaX[i]<<','<<r.deltaY[i]<<','<<r.divPressure[i]<<','<<r.divRepair[i]<<','<<r.splash[i]<<','<<r.fitStatus[i]<<','<<r.operators[i]<<','<<r.localDU[i]<<','<<r.localDV[i]<<','<<r.ddcScale[i]
                   <<','<<(r.smoothDU.empty()?0:r.smoothDU[i])<<','<<(r.smoothDV.empty()?0:r.smoothDV[i])<<'\n';
        }
        if(retry||step%32==0){samples.flush();edges.flush();}
    }
};
}
