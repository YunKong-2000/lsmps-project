#include "model.hpp"
#include <nlohmann/json.hpp>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <chrono>
#include <algorithm>
namespace fs=std::filesystem;
namespace ls {
using J=nlohmann::json;
struct Args {
    std::string name,dir=LSMPS_CASE_DIR;
    fs::path out;
    bool init=false,dump=false,check=false,tests=false;
    double dp=0,dt=0,end=0,period=-1;
    double filter=-1,pair=0,wallWeight=.25;
    std::string projection;
    int projectionIters=16,adjointIters=0;
    bool surfaceRows=true;
    bool splash=false,rankRepair=false;
    bool coupled=false,typeB=false,ddc=false,smooth=false;
    int steps=0;
    bool dynamic=false,mms=false;
    std::string shift,shiftWall,surface,traceIds,traceSteps;
    bool cornerAudit=false;
    std::string pressureWall="wet",wallDiv="independent";
    double captureFrom=0;
    bool predictShift=false,slideShift=false;
    double adaptiveCap=0,volumeShift=0;
    double scanRadius=0,coneAngle=0,countRatio=0;
    double lightRadius=0,lightGap=0,lightAngle=0;
    int diskRun=0,lightBins=0;
    double tensorGain=-1,shiftTime=0;
    std::string remap="taylor";
    bool freezeSurface=false,shiftAudit=false;
};
Args parse(int argc,char** argv){
    Args args;
    for(int i=1;i<argc;++i){
        std::string flag=argv[i];
        auto value=[&](){
            if(++i>=argc) throw Error(2,"missing value for "+flag);
            return std::string(argv[i]);
        };
        auto positive=[&](){
            std::string s=value();
            size_t pos=0;
            double x=std::stod(s,&pos);
            if(pos!=s.size()||!std::isfinite(x)||x<=0)throw Error(2,"invalid "+flag);
            return x;
        };
        if(flag=="--case")args.name=value();
        else if(flag=="--case-dir")args.dir=value();
        else if(flag=="--init-only")args.init=true;
        else if(flag=="--check")args.check=true;
        else if(flag=="--accuracy")args.mms=true;
        else if(flag=="--self-test")args.tests=true;
        else if(flag=="--dump-ppe")args.dump=true;
        else if(flag=="--dp")args.dp=positive();
        else if(flag=="--dt-max")args.dt=positive();
        else if(flag=="--volume-gain"||flag=="--reentry"){
            if(value()!="0")throw Error(2,"volume feedback and reentry are disabled");
        }
        else if(flag=="--projection"){
            args.projection=value();args.dynamic=true;
            if(args.projection!="standard"&&args.projection!="compatible")throw Error(2,"invalid projection");
        }
        else if(flag=="--coupled-gradient"){args.coupled=true;args.dynamic=true;}
        else if(flag=="--type-b"){args.typeB=true;args.dynamic=true;}
        else if(flag=="--ddc"){args.ddc=true;args.dynamic=true;}
        else if(flag=="--surface-smooth"){args.smooth=true;args.dynamic=true;}
        else if(flag=="--impact-audit"){args.cornerAudit=true;args.dynamic=true;}
        else if(flag.rfind("--corner-",0)==0)
            throw Error(2,"regional corner overrides retired; see CORNER.md for historical replay");
        else if(flag=="--splash"){args.splash=true;args.dynamic=true;}
        else if(flag=="--rank-repair"){args.rankRepair=true;args.dynamic=true;}
        else if(flag=="--interior-only"){args.surfaceRows=false;args.dynamic=true;}
        else if(flag=="--adjoint-iters"){
            double v=positive();
            if(v!=std::floor(v)||v>5000)throw Error(2,"invalid adjoint iteration budget");
            args.adjointIters=int(v);args.dynamic=true;
        }
        else if(flag=="--projection-iters"){
            double v=positive();
            if(v!=std::floor(v)||v>1000)throw Error(2,"bad constraint iteration budget");
            args.projectionIters=int(v);args.dynamic=true;
        }
        else if(flag=="--pair-viscosity"||flag=="--wall-weight"){
            auto s=value();size_t pos;double v=std::stod(s,&pos);
            if(pos!=s.size()||!(v>=0&&v<=4))throw Error(2,"invalid "+flag);
            (flag=="--pair-viscosity"?args.pair:args.wallWeight)=v;
            args.dynamic=true;
        }
        else if(flag=="--filter"){
            auto s=value();size_t pos;args.filter=std::stod(s,&pos);
            if(pos!=s.size() || !(args.filter>=0&&args.filter<=1))throw Error(2,"filter must be in [0,1]");
            args.dynamic=true;
        }
        else if(flag=="--wall-divergence"){
            args.wallDiv=value();args.dynamic=true;
            if(args.wallDiv!="independent"&&args.wallDiv!="edge"&&args.wallDiv!="affine")
                throw Error(2,"invalid wall divergence mode");
        }
        else if(flag=="--pressure-wall"){
            auto mode=value();
            if(mode!="wet"&&mode!="support"&&mode!="radial"&&mode!="combined")
                throw Error(2,"unknown pressure wall variant");
            args.pressureWall=mode;args.dynamic=true;
        }
        else if(flag=="--pressure-capture-from"){args.captureFrom=positive();args.dynamic=true;}
        else if(flag=="--predict-shift"){args.predictShift=true;args.dynamic=true;}
        else if(flag=="--slide-shift"){args.slideShift=true;args.dynamic=true;}
        else if(flag=="--adaptive-cap"){args.adaptiveCap=positive();args.dynamic=true;}
        else if(flag=="--volume-shift"){args.volumeShift=positive();args.dynamic=true;}
        else if(flag=="--trace-ids"){args.traceIds=value();args.dynamic=true;}
        else if(flag=="--trace-steps"){args.traceSteps=value();args.dynamic=true;}
        else if(flag=="--dynamic")args.dynamic=true;
        else if(flag=="--end")args.end=positive();
        else if(flag=="--field-period")args.period=positive();
        else if(flag=="--surface"){
            args.surface=value();
            if(args.surface.empty())throw Error(2,"empty surface mode");
            args.dynamic=true;
        }else if(flag=="--surface-range"){args.scanRadius=positive();args.dynamic=true;
        }else if(flag=="--cone-angle"){args.coneAngle=positive();args.dynamic=true;
        }else if(flag=="--count-ratio"){args.countRatio=positive();args.dynamic=true;
        }else if(flag=="--light-radius"){args.lightRadius=positive();args.dynamic=true;
        }else if(flag=="--light-gap"){args.lightGap=positive();args.dynamic=true;
        }else if(flag=="--light-angle"){args.lightAngle=positive();args.dynamic=true;
        }else if(flag=="--light-bins"){
            double v=positive();
            if(v!=std::floor(v)||v>360)throw Error(2,"invalid light bins");
            args.lightBins=int(v);
            args.dynamic=true;
        }else if(flag=="--disk-run"){
            double v=positive();
            if(v!=std::floor(v)||v>32)throw Error(2,"invalid disk run");
            args.diskRun=int(v);
            args.dynamic=true;
        }
        else if(flag=="--shift"){
            args.shift=value();
            if(args.shift!="off" && args.shift!="zoned" && args.shift!="regular"&&args.shift!="tensor")throw Error(2,"invalid shift mode");
        }else if(flag=="--wall-shift"){
            args.shiftWall=value();args.dynamic=true;
            if(args.shiftWall!="locked"&&args.shiftWall!="unilateral"&&args.shiftWall!="guarded"&&args.shiftWall!="clearance")throw Error(2,"invalid shift wall");
        }else if(flag=="--remap"){
            args.remap=value();args.dynamic=true;
        }else if(flag=="--shift-time"){
            args.shiftTime=positive();args.dynamic=true;
        }else if(flag=="--freeze-surface-shift"){
            args.freezeSurface=true;args.dynamic=true;
        }else if(flag=="--shift-audit"){
            args.shiftAudit=true;args.dynamic=true;
        }else if(flag=="--tensor-gain"){
            auto s=value();size_t pos;
            args.tensorGain=std::stod(s,&pos);args.dynamic=true;
            if(pos!=s.size()||!(args.tensorGain>=0&&args.tensorGain<=.2))throw Error(2,"invalid tensor gain");
        }else if(flag=="--steps"){
            double count=positive();
            if(std::floor(count)!=count||count>1e9)throw Error(2,"invalid step count");
            args.steps=int(count);
        }else if(flag=="--output")args.out=value();
        else throw Error(2,"unknown option "+flag);
    }
    if(args.name.empty()&&!args.tests&&!args.mms)throw Error(2,"expected --case NAME [--init-only | --steps N | --end TIME] [--output DIR]");
    args.dynamic=args.dynamic||args.steps>1||args.end>0||args.period>=0||!args.shift.empty();
    if(!args.init && !args.dynamic && !args.tests && args.name!="hydrostatic" && args.name!="rotating_square"){
        args.dynamic=true;args.steps=1;
    }
    if(args.init && (args.dynamic||args.steps))throw Error(2,"cannot advance init-only");
    if(args.init&&args.dump)throw Error(2,"cannot dump a PPE for initialization");
    if(args.out.empty()){
        auto path=std::getenv("LSMPS_OUTPUT_DIR");
        if(path&&*path)args.out=path;
        else args.out=fs::path("results")/args.name/std::to_string(
            std::chrono::system_clock::now().time_since_epoch().count());
    }
    return args;
}
template<class Writer> void save(const fs::path& path,Writer writer){
    auto temp=path;temp+=".part";
    std::ofstream file;
    file.exceptions(std::ios::failbit|std::ios::badbit);
    file.open(temp);
    file<<std::setprecision(17);
    writer(file);
    file.close();
    fs::rename(temp,path);
}
}

#include "vtk.hpp"
namespace ls {
void write_data(const fs::path& root,const Case& c,const Result& r,bool dump){
    const auto& f=c.cloud;
    save(root/"projection.csv",[&](auto& o){
        o<<"id,row,x_star,y_star,u_star,v_star,p_pa,u,v,x,y,div_star,div_corrected\n";
        for(size_t i=0;i<f.x.size();++i)
            o<<f.id[i]<<','<<r.row[i]<<','<<r.xp[i]<<','<<r.yp[i]<<','<<r.up[i]<<','<<r.vp[i]
             <<','<<r.pressure[i]<<','<<r.u[i]<<','<<r.v[i]<<','<<r.x[i]<<','<<r.y[i]
             <<','<<r.div[i]<<','<<r.divAfter[i]<<'\n';
    });
    if(!dump)return;
    auto m=r.rhs.size();
    save(root/"A.mtx",[&](auto& o){
        o<<"%%MatrixMarket matrix coordinate real general\n"<<m<<" "<<m<<" "<<r.val.size()<<"\n";
        for(size_t i=0;i<m;++i) for(int k=r.ptr[i];k<r.ptr[i+1];++k)
            o<<i+1<<" "<<r.col[k]+1<<" "<<r.val[k]<<"\n";
    });
    save(root/"rhs.csv",[&](auto& o){o<<"rhs_scaled\n";for(double v:r.rhs)o<<v<<"\n";});
    save(root/"neighbors.csv",[&](auto& o){
        o<<"point,neighbor\n";
        for(size_t i=0;i+1<r.offset.size();++i)
            for(int k=r.offset[i];k<r.offset[i+1];++k)o<<i<<","<<r.neighbor[k]<<"\n";
    });
}
}
#include "trace.hpp"
#include "pressure_capture.hpp"
#include "evolve.hpp"
namespace ls {
int execute(const Args& args,fs::path& batch){
    auto dev=device();
    if(args.mms){accuracy(args.dir);return 0;}
    if(args.tests){self_test();std::cout<<dev.name<<" self-test passed\n";return 0;}
    Case c=load_case(args.dir,args.name,args.dp,args.dt);
    auto& f=c.cloud;
    J summary={{"case",c.name},{"particles",f.x.size()},{"wall_samples",f.walls.size()},
               {"dt_s",c.dt},{"pressure_scale_pa",c.scale},{"backend",dev.backend},
               {"stage",args.init?"init":"first_projection"},{"shift_applied",false}};
    if(!args.check){
        fs::create_directories(args.out);
        auto stage=args.dynamic?"dynamic":"m0m2";
        if(!fs::create_directory(args.out/stage))throw Error(7,"output batch already exists");
        batch=args.out/stage;
        save(batch/"config.json",[&](auto& o){o<<c.json<<"\n";});
        J env={{"name",dev.name},{"uuid",dev.uuid},{"arch",dev.arch},{"free_bytes",dev.freeBytes},
               {"driver",dev.driver},{"runtime",dev.runtime},{"backend",dev.backend}};
        save(batch/"environment.json",[&](auto& o){o<<env.dump(2)<<"\n";});
        save(batch/"walls.csv",[&](auto& o){
            o<<"point,face,x,y,nx,ny,length,kind\n";
            size_t k=f.x.size();
            for(auto& w:f.walls)o<<k++<<','<<w.face<<','<<w.x<<','<<w.y<<','<<w.nx<<','<<w.ny<<','<<w.length<<','<<w.kind<<"\n";
        });
        write_vtp(batch/"initial.vtp",c,nullptr);
        write_walls(batch/"walls.vtp",c.cloud);
    }
    double area=0;
    for(size_t i=0;i<f.x.size();++i){
        area+=f.area[i];
        if(f.id[i]!=i||!(f.area[i]>0)||!std::isfinite(f.x[i]+f.y[i]+f.u[i]+f.v[i]))
            throw Error(4,"invalid seed");
    }
    if(args.check&&args.init){
        auto g=J::parse(c.json).at("geometry");
        double expected=0;
        if(c.name=="rotating_square") expected=std::pow(g.at("side_m").get<double>(),2);
        else expected=g.at(c.name=="dam_break"?"column_width_m":"width_m").get<double>()*
                      g.at(c.name=="channel"?"height_m":"water_depth_m").get<double>();
        if(std::abs(area-expected)>1e-9*expected)throw Error(6,"seed area regression");
        for(const auto& w:f.walls)
            if(w.length<=0||w.length>c.h*(1+1e-10)||std::abs(std::hypot(w.nx,w.ny)-1)>1e-12)
                throw Error(6,"invalid wall sample");
    }
    summary["area_m2"]=area;
    if(args.dynamic)evolve(c,args,batch,summary);
    else if(!args.init){
        Result r=project(c,args.dump);
        auto rep=r.report;
        summary.update({{"unknowns",r.ptr.size()-1},{"nnz",r.ptr.back()},{"iterations",rep.iterations},
            {"restarts",rep.restarts},{"initial_residual",rep.initial},{"true_residual",rep.residual},
            {"tolerance",rep.tolerance},{"expanded_rows",r.expanded}});
        if(!args.check){
            write_data(batch,c,r,args.dump);
            write_pressure(batch/"pressure.vtp",f.id,r);
            write_vtp(batch/"step_000001.vtp",c,&r);
        }
        if(c.name=="hydrostatic"){
            double top=*std::max_element(r.yp.begin(),r.yp.end()),dp=0,acc=0;
            for(size_t i=0;i<r.x.size();++i){
                dp=std::max(dp,std::abs(r.pressure[i]-c.rho*(-c.gy)*(top-r.yp[i]))/c.scale);
                acc=std::max(acc,std::hypot(r.u[i],r.v[i])/(-c.gy*c.dt));
            }
            summary["max_discrete_pressure_error"]=dp;
            summary["max_acceleration_over_g"]=acc;
            summary["physical_head_bias_pa"]=.5*c.h*c.rho*(-c.gy);
            if(args.check&&(dp>=1e-6||acc>=1e-6))throw Error(6,"hydrostatic regression");
        }else{
            if(f.x.size()%2==0 && args.check)throw Error(2,"center test requires odd point count");
            if(f.x.size()%2==1){
                double p=r.pressure[f.x.size()/2]/c.scale;
                summary["center_pressure_scaled"]=p;
                if(args.check&&std::abs(p/(-.147342706563)-1)>.001)
                    throw Error(6,"square center pressure regression");
            }
        }
    }
    if(!args.check)save(batch/"summary.json",[&](auto& o){o<<summary.dump(2)<<"\n";});
    std::cout<<summary.dump(2)<<"\n";
    if(!args.check)std::cout<<"Output: "<<batch<<"\n";
    return 0;
}
}
int main(int argc,char** argv){
    fs::path batch;
    try{return ls::execute(ls::parse(argc,argv),batch);}
    catch(const std::exception& e){
        auto err=dynamic_cast<const ls::Error*>(&e);
        int code=err?err->code:(dynamic_cast<const std::system_error*>(&e)?7:2);
        std::cerr<<"lsmps: "<<e.what()<<"\n";
        if(!batch.empty()){
            std::ofstream out(batch/"failure.json");
            out<<ls::J{{"code",code},{"message",e.what()}}.dump(2)<<"\n";
        }
        return code;
    }
}
