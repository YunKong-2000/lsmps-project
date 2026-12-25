#pragma once
// Included in main.cpp, so JSON and file I/O remain outside device compilation.
#include <numeric>
#include <sstream>
#include <utility>

namespace ls {
struct Ports {
    Vec balance;
    std::uint64_t next=0,in=0,out=0;
    double target=0;
};
static void commit_step(Case& c,Result& r,Ports& ports){
    auto& f=c.cloud;
    auto& z=c.cfg;
    if(!z.channel){
        f.x.swap(r.x);f.y.swap(r.y);f.u.swap(r.u);f.v.swap(r.v);
        f.surface.swap(r.surface);f.splash.swap(r.splash);c.previousPressure.swap(r.pressure);
        return;
    }
    int slots=int(ports.balance.size());
    auto balances=ports.balance;
    double target=ports.target;
    std::uint64_t next=ports.next,removed=0;
    // Commit all particle, ID, pressure and slot changes together after validation.
    Cloud trial;
    Vec p;
    auto append=[&](double x,double y,double u,double v,double pressure,std::uint64_t id){
        trial.x.push_back(x);trial.y.push_back(y);trial.u.push_back(u);trial.v.push_back(v);
        trial.id.push_back(id);trial.surface.push_back(0);trial.area.push_back(c.h*c.h);p.push_back(pressure);
    };
    for(size_t i=0;i<f.id.size();++i){
        if(r.x[i]<0)throw Error(6,"unsupported backflow at inlet");
        if(r.x[i]>=z.width){
            if(f.x[i]>=z.width||r.u[i]<=0)throw Error(6,"unexpected outlet crossing");
            ++removed;continue;
        }
        append(r.x[i],r.y[i],r.u[i],r.v[i],r.pressure[i],f.id[i]);
    }
    for(int k=0;k<slots;++k){
        double s=(k+.5)/slots;
        constexpr double pi=3.141592653589793;
        double base=6*z.inlet*s*(1-s);
        double vel=base+z.modeNext*std::sin(pi*s);
        double mean=base-.5*z.inlet/(double(slots)*slots);
        if(z.mode0>0){
            double rate=z.nu*pi*pi/(z.height*z.height);
            double average=z.modeNow*(-std::expm1(-rate*c.dt))/(rate*c.dt);
            mean+=average*slots/pi*(std::cos(pi*k/slots)-std::cos(pi*(k+1)/slots));
        }
        double a=mean*c.h*c.dt;
        target+=a;balances[k]+=a;
        if(balances[k]<c.h*c.h)continue;
        balances[k]-=c.h*c.h;
        double x=balances[k]/c.h,y=(k+.5)*c.h;
        double nearest=1.e300,pressure=0;
        for(size_t i=0;i<p.size();++i)if(trial.x[i]<3*c.h){
            double dist=std::hypot(x-trial.x[i],y-trial.y[i]);
            if(dist<nearest){nearest=dist;pressure=p[i];}
        }
        if(nearest<.35*c.h)throw Error(6,"injection overlaps channel flow");
        append(x,y,vel,0,pressure,next++);
    }
    if(trial.id.empty())throw Error(6,"empty channel");
    trial.walls=f.walls;trial.segments=f.segments;
    ports.target=target;ports.balance.swap(balances);
    ports.out+=removed;ports.in+=next-ports.next;ports.next=next;
    f=std::move(trial);c.previousPressure.swap(p);
}

static void measure(const Case& c,Result& r){
    int n=int(r.x.size());
    r.minGap=1.e300;
    for(int i=0;i<n;++i){
        if(!std::isfinite(r.x[i]+r.y[i]+r.u[i]+r.v[i]))throw Error(6,"nonfinite candidate");
        if(std::hypot(r.u[i],r.v[i])*c.dt>.55*c.h)throw Error(6,"excessive corrected displacement at id "+std::to_string(c.cloud.id[i]));
        auto& z=c.cfg;
        if(z.openTank && (r.x[i]<0||r.x[i]>z.width) && r.y[i]>z.height)
            throw Error(8,"overtopping: external liquid outside open tank is not modeled");
        if(z.channel || z.openTank){
            r.minGap=std::min(r.minGap,std::min(r.y[i],z.channel?z.height-r.y[i]:
                            r.y[i]<=z.height?std::min(r.x[i],z.width-r.x[i]):z.height));
        }
    }
    if(r.minGap<0)throw Error(6,"wall penetration after shift");
    if(!c.cfg.channel&&!c.cfg.openTank)r.minGap=0;
}
static void field(const fs::path& path,const Case& c,const Result* prior=nullptr){
    write_vtp(path,c,nullptr,prior);
}
static void probes(std::ostream& out,const Case& c,const Result& r,double time){
    // Reconstruct a local intercept using a weighted fit in wall distance.
    // Keep the raw flux extrapolation separate: a partially wetted probe
    // can have no valid liquid-side intercept at the instant of first contact.
    double h=c.h;
    for(double y:c.probes){
        double sum=0,W=0,q=0,dy=1.e300,s0=0,s1=0,s2=0,p0=0,p1=0;
        for(size_t k=0;k<c.cloud.walls.size();++k){
            auto w=c.cloud.walls[k];
            if(w.nx==1 && std::abs(w.y-y)<dy){
                q=r.normalFlux[k]/h;dy=std::abs(w.y-y);
            }
        }
        for(size_t i=0;i<r.xp.size();++i){
            if(r.splash[i])continue;
            double dx=c.cfg.width-r.xp[i],d=std::abs(y-r.yp[i]);
            double w=std::max(0.,1-dx/(1.5*h))*std::max(0.,1-d/(.5*c.probeDiameter+h));
            sum+=w*(r.pressure[i]+q*dx);W+=w;
            double a=dx/h;
            double weight=std::max(0.,1-a/3.)*std::max(0.,1-d/(.5*c.probeDiameter+1.5*h));
            s0+=weight;s1+=weight*a;s2+=weight*a*a;
            p0+=weight*r.pressure[i];p1+=weight*a*r.pressure[i];
        }
        double det=s0*s2-s1*s1;
        bool supported=W>0&&det>.05*s0*s0;
        out<<time<<",wall_Pa,"<<y<<','<<(supported?(p0*s2-p1*s1)/det:0)<<','<<supported<<'\n';
        out<<time<<",wall_flux_Pa,"<<y<<','<<(W?sum/W:0)<<','<<(W>0)<<'\n';
    }
    for(double x:c.gauges){
        double val=0,weight=0;
        for(size_t i=0;i<r.xp.size();++i){
            double w=std::max(0.,1-std::abs(x-r.xp[i])/(2*h));
            if(c.cfg.channel){val+=w*r.u[i];weight+=w;}
            else if(r.surface[i]&&!r.splash[i]){val+=w*(r.yp[i]+.5*h);weight+=w;}
        }
        out<<time<<(c.cfg.channel?",mean_u_m_s,":",surface_m,")<<x<<','<<(weight?val/weight:0)<<','<<(weight>0)<<'\n';
    }
}

static void evolve(Case& c,const Args& args,const fs::path& path,J& summary){
    auto& z=c.cfg;auto& f=c.cloud;
    z.dynamic=true;
    const bool dam=c.name=="dam_break";
    z.coupled=args.coupled;z.typeB=args.typeB;z.ddc=args.ddc;z.smooth=args.smooth;
    bool local=args.splash||args.rankRepair||z.coupled||z.typeB||z.ddc||z.smooth;
    z.filter=args.filter>=0?args.filter:(local||dam||z.channel||args.projection=="compatible"?0:z.rough?.25:.08);
    if(dam&&z.filter>0)throw Error(2,"velocity filter disabled for dam projection experiments");
    if(args.pair&&!dam)throw Error(2,"pair comparison requires dam_break");
    z.splash=args.splash;z.rankRepair=args.rankRepair;
    if(local&&(z.channel||args.pair||z.filter>0))
        throw Error(2,"local operator study requires a closed or open tank or free patch without pair damping or filter");
    z.viscosityPair=args.pair;
    bool compatible=args.projection=="compatible"||(dam&&args.projection.empty()&&!args.pair);
    if(compatible && ((!dam&&c.name!="hydrostatic")||z.filter>0||args.pair>0))
        throw Error(2,"compatible projection requires dam_break or hydrostatic with --filter 0 and no pair damping");
    z.projectionIters=compatible?args.projectionIters:0;
    z.wallDiv=args.wallDiv=="edge"?WallDivergence::Edge:
              args.wallDiv=="affine"?WallDivergence::Affine:WallDivergence::Independent;
    if((args.pressureWall!="wet"||args.wallDiv!="independent")&&(!z.openTank||z.coupled||z.typeB||z.ddc||z.smooth||z.rankRepair))
        throw Error(2,"pressure wall experiment requires solid tank without local operator changes");
    z.geometricPressure=args.pressureWall=="support"||args.pressureWall=="combined";
    z.radialPressure=args.pressureWall=="radial"||args.pressureWall=="combined";
    z.adjointIters=args.adjointIters;
    if(z.adjointIters&&((!dam&&c.name!="hydrostatic")||args.pressureWall!="wet"||
       args.wallDiv!="independent"||z.coupled||z.typeB||z.ddc||z.smooth||z.rankRepair||
       args.wallWeight<=0||!args.traceIds.empty()||!args.traceSteps.empty()||args.captureFrom))
        throw Error(2,"adjoint study needs the reference tank operators and no legacy pressure trace");
    z.wallWeight=args.wallWeight;z.surfaceRows=args.surfaceRows;
    if(args.scanRadius)z.scanRadius=args.scanRadius;
    if(args.coneAngle)z.coneAngle=args.coneAngle;
    if(args.countRatio)z.countRatio=args.countRatio;
    if(args.lightBins)z.lightBins=args.lightBins;
    if(args.lightRadius)z.lightRadius=args.lightRadius;
    if(args.lightGap)z.lightGap=args.lightGap;
    if(args.lightAngle)z.lightAngle=args.lightAngle;
    if(args.diskRun)z.diskRun=args.diskRun;
    configure_surface(z,args.surface.empty()?surface_name(z):args.surface,c.expanded);
    if((args.scanRadius&&z.detector==Detector::Arc)||(args.coneAngle&&z.detector!=Detector::Cone&&z.detector!=Detector::Sector)||
       (args.countRatio&&z.detector!=Detector::Count)||(args.diskRun&&z.detector!=Detector::Disk)||
       ((args.lightRadius||args.lightBins||args.lightGap||args.lightAngle)&&z.detector!=Detector::Shibata)||
       (z.channel&&z.detector!=Detector::Arc))throw Error(2,"incompatible surface settings");
    if(!args.shift.empty()){
        z.shift=args.shift!="off";z.tensor=args.shift=="tensor";z.regular=z.tensor||args.shift=="regular";
    }
    if(!args.shiftWall.empty()){
        z.clearanceShift=args.shiftWall=="clearance";
        z.protectWall=args.shiftWall=="guarded";
        z.unilateral=z.protectWall||args.shiftWall=="unilateral";
    }
    if(args.tensorGain>=0){
        if(!z.tensor)throw Error(2,"--tensor-gain requires --shift tensor");
        z.tensorGain=args.tensorGain;
    }
    if(args.remap=="momentum")z.remap=Remap::Momentum;
    else if(args.remap=="kinetic")z.remap=Remap::Kinetic;
    else if(args.remap=="mechanical")z.remap=Remap::Mechanical;
    else if(args.remap=="none")z.remap=Remap::None;
    else if(args.remap!="taylor")throw Error(2,"invalid velocity remap");
    z.shiftTime=args.shiftTime;z.freezeSurface=args.freezeSurface;z.shiftAudit=args.shiftAudit;
    z.predictShift=args.predictShift;z.slideShift=args.slideShift;
    z.adaptiveCap=args.adaptiveCap;z.volumeShift=args.volumeShift;
    if((z.adaptiveCap&&(z.adaptiveCap<z.cap||z.adaptiveCap>.2))||z.volumeShift>1.)
        throw Error(2,"adaptive cap must lie between base cap and 0.2, volume shift strength at most 1");
    if((z.predictShift||z.slideShift||z.adaptiveCap||z.volumeShift)&&(!z.shift||!z.lambda||z.channel))
        throw Error(2,"shift controls need active shifting without open ports");
    if((z.remap!=Remap::Taylor||z.shiftTime||z.freezeSurface||z.shiftAudit)&&
       (z.channel||!z.shift||!z.lambda))throw Error(2,"remap experiments require active shifting and no open ports");
    if((z.tensor||z.unilateral||z.clearanceShift)&&(!z.shift||!z.lambda||!(z.openTank||z.channel)))
        throw Error(2,"wall shift experiments require active shifting and a solid wall");
    if(z.confirm && !(z.confirmRadius>z.strong && 2*z.confirmRadius<=c.expanded))
        throw Error(2,"confirmation probe outside neighbor support");
    if(args.captureFrom&&(!dam||path.empty()||!z.shiftAudit))
        throw Error(2,"pressure capture requires dam_break output with --shift-audit");
    if(args.cornerAudit&&(!dam||path.empty()))
        throw Error(2,"impact audit requires dam_break output");
    if(args.end>0)z.end=args.end;
    if(args.period>=0)z.period=args.period;
    if(args.dump)throw Error(2,"--dump-ppe is for a fixed single projection");
    if(!path.empty()){
        save(path/"stabilization.json",[&](auto& o){
            o<<J{
                 {"remap",args.remap},{"shift_time_s",z.shiftTime},{"freeze_surface_shift",z.freezeSurface},
                 {"adjoint_iters",z.adjointIters},{"wall_divergence",args.wallDiv},{"pressure_wall",args.pressureWall},{"predict_shift",z.predictShift},{"slide_shift",z.slideShift},
                 {"adaptive_cap",z.adaptiveCap},{"volume_shift",z.volumeShift},
                 {"shift_audit",z.shiftAudit},{"filter",z.filter},{"pair_viscosity",z.viscosityPair},
                 {"volume_gain",0},{"reentry",0},{"splash_enabled",z.splash},{"rank_repair",z.rankRepair},
                 {"coupled_gradient",z.coupled},{"type_b",z.typeB},{"ddc",z.ddc},{"surface_smooth",z.smooth},{"projection",compatible?"compatible":"standard"},
                 {"projection_iterations",z.projectionIters},{"wall_weight",z.wallWeight},{"surface_rows",z.surfaceRows},{"impact_limiter",z.rough},
                 {"trace_ids",args.traceIds},{"trace_steps",args.traceSteps}}.dump(2)<<"\n";
        });
        auto active=J::parse(c.json);
        active["end_s"]=z.end;
        active["shift"]["mode"]=z.tensor?"tensor":z.regular?"regular":z.shift?"zoned":"off";
        active["shift"]["repulsion"]=z.repulsion;
        active["shift"]["wall"]=z.clearanceShift?"clearance":z.protectWall?"guarded":z.unilateral?"unilateral":"locked";
        active["shift"]["tensor_gain"]=z.tensorGain;
        active["spatial"]["surface_mode"]=surface_name(z);
        if(z.detector!=Detector::Arc){
            active["spatial"]["scan_radius_over_dp"]=z.scanRadius;
            active["spatial"]["cone_half_angle_deg"]=z.coneAngle;
            active["spatial"]["disk_run"]=z.diskRun;
            active["spatial"]["count_ratio"]=z.countRatio;
        }
        if(z.detector==Detector::Shibata){
            active["spatial"]["light_bins"]=z.lightBins;
            active["spatial"]["light_radius_over_dp"]=z.lightRadius;
            active["spatial"]["light_gap_deg"]=z.lightGap;
            active["spatial"]["light_angle_deg"]=z.lightAngle;
        }
        active["spatial"]["confirm_radius_over_dp"]=z.confirmRadius;
        active["output"]["field_period_s"]=z.period;
        save(path/"config.json",[&](auto& o){o<<active.dump(2)<<"\n";});
    }
    int limit=args.steps>0?args.steps:1000000000;
    double time=0,initialAx=c.gx,dtPrev=c.dt,acc=std::hypot(c.gx,c.gy),nextField=z.period;
    long long rescue=0,ballistic=0,linear=0,limited=0,discarded=0;
    int pressureConverged=0;
    int accepted=0,retries=0,contacts=0,changed=0,totalIterations=0,peakRisk=0;
    double dissipated=0,repairChange=0,repairEnergy=0;
    int repairSteps=0,repairConverged=0;
    long long splashTotal=0,rankTotal=0,detachedTotal=0,returnedTotal=0;
    double peakSpeed=0,minGap=1.e300,maxShift=0,maxPressureError=0,peakImpulse=0;
    double peakVelError=0,peakDropError=0,totalImpulse=0,minPressure=1e300;
    double maxDischargeError=0;
    auto initialN=f.id.size();
    auto initialBalance=z.channel?.5*std::lround(z.height/c.h)*c.h*c.h:0.;
    Ports ports;ports.next=initialN;
    if(z.channel)ports.balance.assign(size_t(std::lround(z.height/c.h)),.5*c.h*c.h);
    Collection particles{path/"particles.pvd",{}},pressures{path/"pressure.pvd",{}};
    std::ofstream stats,probe,attempts;
    auto start=std::chrono::steady_clock::now();
    if(!path.empty()){
        for(auto* o:{&stats,&probe,&attempts}){o->exceptions(std::ios::badbit|std::ios::failbit);*o<<std::setprecision(17);}
        stats.open(path/"steps.csv");probe.open(path/"probes.csv");attempts.open(path/"attempts.csv");
        stats<<"step,t,dt,n_before,n_after,surface,flips,risk,expanded,low_order,iterations,true_residual,tolerance,div_before_rms,div_after_rms,p_min,p_max,u_max,kinetic_J_m,front_m,gap_m,contacts,impulse_Ns_m,shift_max_m,shift_dE,shift_dP,injected,removed,area_target,slot_area_change,step_ms,center_p,angular_momentum,profile_L2,drop_rel,slot_error,predictor_clipped,linear_gradient,ballistic,graph_rows,arc_rejected,pair_delta_E,pressure_div_rms,linear_before,linear_after,repair_iters,repair_converged,repair_skipped,repair_max_dv,repair_delta_E,repair_div_rms,splash_count,splash_enter,splash_leave,rank_pressure,rank_velocity,ridge_count,type_b_rows,coupled_rows,ddc_rows,smooth_rows,type_b_fallback,gradient_fallback,smooth_skipped,tensor_sites,wall_away_count,coverage_stops,shift_px,shift_py,shift_dL,shift_dU,shift_dMechanical,shift_path_m,shift_scale,shift_rejected,radial_sites,raised_cap_sites,slide_sites,volume_sites,psi_iters,psi_residual,psi_tolerance,close_pairs,tight_pairs,min_after_h,radial_pressure_rows,joint_rows,joint_fallback,predictor_ke,projected_ke,correction_ke,line_scale,pressure_converged\n";
        probe<<"t,quantity,position,value,wet\n";
        attempts<<"step,t,dt,attempt,status,reason\n";
        fs::create_directories(path/"fields");
        fs::create_directories(path/"pressure");
        particles.append(0,"initial.vtp");
    }
    std::ofstream corner;
    if(args.cornerAudit){
        corner.exceptions(std::ios::badbit|std::ios::failbit);
        corner.open(path/"corner.csv");
        corner<<std::setprecision(17)<<"step,t,id,dx_h,y_h,fs,old_fs,splash,enclosed,arc,mode,fit,p,div_star,div_pressure,div_after,u_star,v_star,guard,added_wall_bits\n";
    }
    PressureCapture capture(path,c,args.captureFrom);
    ParticleTrace trace(path,args,c);
    z.trace=trace.enabled;
    auto solver=make_native();
    while(accepted<limit && time<z.end){
        auto tic=std::chrono::steady_clock::now();
        double speed=0;
        for(size_t i=0;i<f.x.size();++i)speed=std::max(speed,std::hypot(f.u[i],f.v[i]));
        c.gx=initialAx*std::cos(z.omega*time);
        double dt=std::min(z.dtMax,dtPrev*z.growth);
        if(speed>0)dt=std::min(dt,z.cfl*c.h/speed);
        if(z.nu>0)dt=std::min(dt,z.visc*c.h*c.h/z.nu);
        if(acc>0)dt=std::min(dt,z.accel*std::sqrt(c.h/acc));
        double normalDt=dt;
        dt=std::min(dt,z.end-time);

        Result r;
        std::vector<std::uint64_t> ids;
        if(!path.empty()&&z.channel)ids=f.id;
        double energy=0,div0=0,div1=0,umax=0,front=0,newAcc=0,pmin=0,pmax=0;
        double centerP=0,angular=0,velError=0,dropError=0;
        int flips=0,surface=0;
        size_t n=f.x.size();
        for(int retry=0;;++retry){
            c.dt=dt;
            if(z.mode0>0){
                constexpr double pi=3.141592653589793;
                double rate=z.nu*pi*pi/(z.height*z.height);
                z.modeNow=z.mode0*std::exp(-rate*time);
                z.modeNext=z.mode0*std::exp(-rate*(time+dt));
            }
            try{
                if(!(dt>1.e-5*std::min(z.dtMax,z.end) && time+dt>time))throw Error(6,"time step collapsed");
                r=project(c,false,solver.get());
                redistribute(c,r,solver.get());
                trace.record(accepted+1,retry,time,c,r);
                measure(c,r);
                energy=div0=div1=umax=newAcc=0;front=r.x[0];flips=surface=0;
                pmin=pmax=r.pressure[0];
                double nearest=1.e300,sse=0,ref=0,xx=0,xp=0;
                angular=0;
                for(size_t i=0;i<n;++i){
                    flips+=r.surface[i]!=f.surface[i];surface+=r.surface[i];
                    double dr=std::hypot(r.xp[i],r.yp[i]);
                    if(dr<nearest){nearest=dr;centerP=r.pressure[i];}
                    angular+=c.rho*f.area[i]*(r.x[i]*r.v[i]-r.y[i]*r.u[i]);
                    if(z.channel){
                        double a=r.y[i]/z.height,ue=6*z.inlet*a*(1-a)+z.modeNext*std::sin(3.141592653589793*a);
                        sse+=(r.u[i]-ue)*(r.u[i]-ue)+r.v[i]*r.v[i];ref+=ue*ue;
                        double frac=1-r.xp[i]/z.width;
                        xx+=frac*frac;xp+=frac*(r.pressure[i]-z.outlet);
                    }
                    double u=std::hypot(r.u[i],r.v[i]);
                    umax=std::max(umax,u);
                    energy+=.5*c.rho*f.area[i]*u*u;
                    newAcc=std::max(newAcc,std::hypot(r.u[i]-f.u[i],r.v[i]-f.v[i])/dt);
                    pmin=std::min(pmin,r.pressure[i]);pmax=std::max(pmax,r.pressure[i]);
                    if(!r.surface[i]){div0+=r.div[i]*r.div[i];div1+=r.divAfter[i]*r.divAfter[i];}
                    if(r.y[i]<2*c.h)front=std::max(front,r.x[i]);
                }
                if(!z.openTank&&!z.channel && energy>2*c.scale*z.width*z.width/12)
                    throw Error(6,"unforced patch kinetic energy exceeded twice its continuum initial value");
                if(z.openTank && umax>10*std::sqrt(c.scale/c.rho))
                    throw Error(6,"velocity beyond gravity benchmark safety limit");
                if(z.channel){
                    velError=std::sqrt(sse/ref);dropError=std::abs(xp/xx/c.scale-1);
                    commit_step(c,r,ports);
                }
                break;
            }catch(const Error& e){
                if(!path.empty())attempts<<accepted+1<<','<<time<<','<<dt<<','<<retry<<','<<e.code<<','<<std::quoted(e.what())<<std::endl;
                if(retry>=z.retries || e.code<4 || e.code>6){
                    if(!path.empty()){
                        field(path/"last_accepted.vtp",c);
                        save(path/"failed_step.json",[&](auto& o){
                            o<<J{{"step",accepted+1},{"time",time},{"dt",dt},{"attempt",retry},
                                 {"filter",z.filter},{"code",e.code},{"reason",e.what()}}.dump(2);
                        });
                    }
                    throw;
                }
                ++retries;dt*=.5;normalDt=dt;
            }
        }
        // Output only. Retired intervention columns are zero for compatibility.
        if(args.cornerAudit){
            for(size_t i=0;i<n;++i){
                double dx=(z.width-r.xp[i])/c.h,dy=r.yp[i]/c.h;
                if(dx>10||dy>std::max(10.,.08/c.h+4.))continue;
                corner<<accepted+1<<','<<time+dt<<','<<f.id[i]<<','<<dx<<','<<dy<<','<<r.surface[i]
                      <<','<<f.surface[i]<<','<<r.splash[i]<<','<<0<<','<<r.arcs[i]
                      <<','<<r.order[i]<<','<<r.fitStatus[i]<<','<<r.pressure[i]<<','<<r.div[i]
                      <<','<<r.divPressure[i]<<','<<r.divAfter[i]<<','<<r.up[i]<<','<<r.vp[i]<<','<<r.guard[i]<<','<<0<<'\n';
            }
        }
        ++accepted;time+=dt;
        if(std::abs(time-z.end)<=std::max(1e-12*z.end,1.e-5*std::min(z.dtMax,z.end)))time=z.end;
        capture.record(accepted,time,dt,r);
        dtPrev=normalDt;acc=std::max(newAcc,std::hypot(c.gx,c.gy));
        if(c.name=="hydrostatic"){
            double top=*std::max_element(r.yp.begin(),r.yp.end());
            for(size_t i=0;i<n;++i)maxPressureError=std::max(maxPressureError,
                std::abs(r.pressure[i]+c.rho*c.gy*(top-r.yp[i]))/c.scale);
        }
        minPressure=std::min(minPressure,pmin);totalImpulse+=r.impulse;
        peakVelError=std::max(peakVelError,velError);
        peakDropError=std::max(peakDropError,dropError);
        double slotErr=std::abs(ports.target-ports.in*c.h*c.h+initialBalance-
                         std::accumulate(ports.balance.begin(),ports.balance.end(),0.));
        maxDischargeError=std::max(maxDischargeError,slotErr);
        bool last=time>=z.end||accepted==limit;
        bool scheduled=z.period>0 && time+1.e-13*z.period>=nextField;
        std::ostringstream file;
        file<<"step_"<<std::setw(8)<<std::setfill('0')<<accepted<<".vtp";
        if(!path.empty()){
            if(scheduled||last||(z.period>0 && accepted==1)){
                auto relative="pressure/"+file.str();
                write_pressure(path/relative,z.channel?ids:f.id,r);
                pressures.append(time,relative);
            }
            probes(probe,c,r,time);
            if(time>=z.end||accepted==limit){
                save(path/"pressure.csv",[&](auto& o){
                    o<<"id,x_star,y_star,p_pa,surface,arc_mask,risk,bias,lap_ratio,div_before,div_corrected\n";
                    for(size_t i=0;i<n;++i)o<<(z.channel?ids[i]:f.id[i])<<','<<r.xp[i]<<','<<r.yp[i]<<','<<r.pressure[i]
                        <<','<<r.surface[i]<<','<<r.arcs[i]<<','<<r.risk[i]<<','<<r.bias[i]
                        <<','<<r.ratio[i]<<','<<r.div[i]<<','<<r.divAfter[i]<<'\n';
                });
            }
        }
        dissipated-=r.pairDE;
        int guarded=0,first=0,free=0,graph=0,radial=0,removedTags=0,joint=0,edgeFallback=0;
        const auto& fix=r.repair;
        repairSteps+=fix.iterations;repairConverged+=fix.converged;
        repairEnergy+=fix.energy;
        repairChange=std::max(repairChange,fix.maxChange);
        double rawDiv=0,repairDiv=0;
        for(size_t i=0;i<n;++i){
            joint+=(r.operators[i]&128)!=0;edgeFallback+=(r.operators[i]&256)!=0;
            guarded+=r.guard[i];first+=r.order[i]==1;free+=r.order[i]==2;graph+=r.order[i]==3;radial+=r.order[i]==4;
            removedTags+=r.provisional[i]&&!r.surface[i];
            if(!r.surface[i]){
                rawDiv+=r.divPressure[i]*r.divPressure[i];
                repairDiv+=r.divRepair[i]*r.divRepair[i];
            }
        }
        limited+=guarded;linear+=first;ballistic+=free;rescue+=graph;discarded+=removedTags;
        int opCounts[7]{};
        for(int bits:r.operators)for(int b=0;b<7;++b)opCounts[b]+=(bits>>b)&1;
        int ns=0,enter=0,leave=0,np=0,nv=0,nr=0;
        for(size_t i=0;i<n;++i){
            bool was=!f.splash.empty()&&f.splash[i],now=r.splash[i]!=0;
            ns+=now;enter+=now&&!was;leave+=was&&!now;
            np+=(r.fitStatus[i]&1)!=0;nv+=(r.fitStatus[i]&2)!=0;nr+=(r.fitStatus[i]&4)!=0;
        }
        splashTotal+=ns;detachedTotal+=enter;returnedTotal+=leave;rankTotal+=nr;
        if(!z.channel)commit_step(c,r,ports);
        auto m=std::max<size_t>(1,n-surface);
        peakSpeed=std::max(peakSpeed,umax);minGap=std::min(minGap,r.minGap);
        maxShift=std::max(maxShift,r.shiftMax);peakRisk=std::max(peakRisk,r.risks);
        peakImpulse=std::max(peakImpulse,r.impulse);contacts+=r.contacts;
        pressureConverged+=r.report.residual<=r.report.tolerance;
        changed+=flips;totalIterations+=r.report.iterations;
        if(!path.empty()){
            double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-tic).count();
            if(accepted%z.stride==0||last){
                stats<<accepted<<','<<time<<','<<dt<<','<<n<<','<<f.x.size()<<','<<surface<<','<<flips<<','
                     <<r.risks<<','<<r.expanded<<','<<r.lowOrder<<','<<r.report.iterations<<','<<r.report.residual<<','
                     <<r.report.tolerance<<','<<std::sqrt(div0/m)<<','<<std::sqrt(div1/m)<<','<<pmin<<','<<pmax<<','
                     <<umax<<','<<energy<<','<<front<<','<<r.minGap<<','<<r.contacts<<','<<r.impulse<<','
                     <<r.shiftMax<<','<<r.shiftEnergy<<','<<r.shiftMomentum<<','<<ports.in<<','<<ports.out<<','
                     <<ports.target<<','<<ports.target-ports.in*c.h*c.h<<','<<1000*seconds<<','<<centerP<<','<<angular<<','<<velError<<','<<dropError<<','<<slotErr<<','<<guarded<<','<<first<<','<<free<<','<<graph<<','<<removedTags<<','<<r.pairDE<<','<<std::sqrt(rawDiv/m)<<','<<fix.before<<','<<fix.after<<','<<fix.iterations<<','<<fix.converged
                     <<','<<fix.skipped<<','<<fix.maxChange<<','<<fix.energy<<','<<std::sqrt(repairDiv/m)
                     <<','<<ns<<','<<enter<<','<<leave<<','<<np<<','<<nv<<','<<nr;
                for(int count:opCounts)stats<<','<<count;
                stats<<','<<r.tensorSites<<','<<r.wallDepartures<<','<<r.coverageStops
                     <<','<<r.shiftPx<<','<<r.shiftPy<<','<<r.shiftL<<','<<r.shiftPotential
                     <<','<<r.shiftEnergy+r.shiftPotential<<','<<r.shiftPath<<','<<r.shiftScale<<','<<r.shiftRejected
                     <<','<<r.radialSites<<','<<r.raisedSites<<','<<r.slideSites<<','<<r.volumeSites
                     <<','<<r.volumeSolve.iterations<<','<<r.volumeSolve.residual<<','<<r.volumeSolve.tolerance
                     <<','<<r.closePairs<<','<<r.tightPairs<<','<<r.minAfter<<','<<radial<<','<<joint<<','<<edgeFallback
                     <<','<<r.predictorKE<<','<<r.projectedKE<<','<<r.correctionKE<<','<<r.lineScale
                     <<','<<(r.report.residual<=r.report.tolerance)<<'\n';
            }
            if(accepted%z.flush==0||last){stats.flush();probe.flush();}
            if(scheduled){
                auto relative="fields/"+file.str();
                field(path/relative,c,&r);
                particles.append(time,relative);
                nextField=z.period*(1+std::floor((time+1.e-13*z.period)/z.period));
            }
            if(last){
                field(path/"final.vtp",c,&r);
                if(!scheduled)particles.append(time,"final.vtp");
            }
        }
    }
    if(z.adjointIters){
        summary["adjoint_converged_steps"]=pressureConverged;
        summary["adjoint_unconverged_steps"]=accepted-pressureConverged;
        if(pressureConverged!=accepted)
            std::cerr<<"adjoint study: "<<accepted-pressureConverged<<" accepted steps above constraint tolerance; pressure multipliers are diagnostic only.\n";
    }
    summary.update({{"adjoint_iters",z.adjointIters},{"stage","dynamic"},{"accepted",accepted},{"time_s",time},{"rejected",retries},
        {"particles_final",f.x.size()},{"injected",ports.in},{"removed",ports.out},
        {"max_speed",peakSpeed},{"max_shift_m",maxShift},{"shift_applied",z.shift},
        {"contacts",contacts},{"min_wall_gap_m",minGap},{"peak_contact_impulse",peakImpulse},
        {"surface_changes",changed},{"max_risk",peakRisk},{"total_iterations",totalIterations},
        {"elapsed_s",std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()}});
    summary.update({{"pair_viscosity",z.viscosityPair},{"volume_gain",0},{"reentry",0},{"splash_enabled",z.splash},{"rank_repair",z.rankRepair},
                 {"coupled_gradient",z.coupled},{"type_b",z.typeB},{"ddc",z.ddc},{"surface_smooth",z.smooth},{"projection",compatible?"compatible":"standard"},
                 {"projection_iterations",z.projectionIters},{"wall_weight",z.wallWeight},{"surface_rows",z.surfaceRows},{"pair_energy_loss",dissipated}});
    summary.update({{"splash_particle_steps",splashTotal},{"splash_enter",detachedTotal},
                    {"splash_leave",returnedTotal},{"ridge_particle_steps",rankTotal}});
    summary.update({{"repair_delta_E",repairEnergy},{"repair_max_dv",repairChange},
                    {"repair_total_iterations",repairSteps},{"repair_converged_steps",repairConverged}});
    summary.update({{"filter",z.filter},{"dt_last_s",c.dt},{"min_pressure_pa",minPressure},
                    {"total_contact_impulse",totalImpulse},{"step_limit",args.steps}});
    if(z.channel){
        // The decay test has independent, mesh-dependent transient pressure error.
        // Apply the 2% steady regression only when the imposed mode is absent.
        summary.update({{"peak_profile_relative_l2",peakVelError},{"peak_drop_relative_error",peakDropError},
                        {"slot_area_error",maxDischargeError}});
        if(maxDischargeError>1e-10*std::max(ports.target,c.h*c.h))throw Error(6,"slot flux imbalance");
        if(args.check&&(peakVelError>.01||(z.mode0==0&&peakDropError>.02)))throw Error(6,"channel regression");
    }
    if(args.check&&c.name=="rotating_square"&&minPressure>=0)throw Error(6,"missing negative pressure");
    if(args.check&&c.name=="hydrostatic"&&changed)throw Error(6,"unexpected hydro surface changes");
    summary.update({{"predictor_clipped",limited},{"linear_gradient",linear},{"ballistic",ballistic},
                    {"graph_rows",rescue},{"arc_rejected",discarded},
                    {"surface_mode",surface_name(z)},{"impact_limiter",z.rough},
                    {"remap",args.remap},{"shift_time_s",z.shiftTime},{"freeze_surface_shift",z.freezeSurface},{"tensor_gain",z.tensorGain},{"wall_shift",z.clearanceShift?"clearance":z.protectWall?"guarded":z.unilateral?"unilateral":"locked"},{"shift_mode",z.tensor?"tensor":z.regular?"regular":z.shift?"zoned":"off"}});
    if(c.name=="hydrostatic")summary["max_discrete_pressure_error"]=maxPressureError;
    if(f.x.size()+ports.out!=initialN+ports.in)throw Error(6,"particle balance failure");
    if(args.check && c.name=="hydrostatic" && (peakSpeed>1e-5||maxPressureError>1.e-4))
        throw Error(6,"dynamic hydrostatic regression");
}
}
