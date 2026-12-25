#include "model.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>

namespace ls {
using J=nlohmann::json;
static void require(bool b,const std::string& s) { if(!b) throw Error(2,s); }
void configure_surface(Settings& z,const std::string& mode,double support){
    require(mode=="legacy"||mode=="verified"||mode=="count"||mode=="cone"||mode=="sector"||mode=="disk"||mode=="shibata","unknown surface mode");
    z.detector=mode=="shibata"?Detector::Shibata:mode=="count"?Detector::Count:mode=="cone"?Detector::Cone:
               mode=="sector"?Detector::Sector:mode=="disk"?Detector::Disk:Detector::Arc;
    z.confirm=mode=="verified";
    if(z.detector==Detector::Arc)return;
    require(z.scanRadius>1 && z.scanRadius<=support,"surface range must be in (1, neighbor support]");
    require(z.coneAngle>0 && z.coneAngle<=90,"invalid cone half-angle");
    require(z.countRatio>0 && z.countRatio<=1,"invalid count ratio");
    require(z.diskRun>0 && z.diskRun<=32,"invalid disk run");
    if(z.detector==Detector::Shibata){
        require(z.lightBins>=8&&z.lightBins<=360,"light bins must be 8..360");
        require(z.lightRadius>0&&z.lightRadius<z.scanRadius,"invalid light radius");
        require(z.lightGap>0&&z.lightGap<=360&&z.lightAngle>0&&z.lightAngle<360,"invalid light angle");
    }
    z.coneCos=std::cos(z.coneAngle*3.14159265358979323846/180.);
    z.referenceCount=0;
    int n=int(std::ceil(z.scanRadius));
    for(int a=-n;a<=n;++a)for(int b=-n;b<=n;++b)
        if((a||b)&&a*a+b*b<z.scanRadius*z.scanRadius)++z.referenceCount;
}
static J read_json(const std::string& path) {
    std::ifstream f(path);
    require(bool(f),"cannot open "+path);
    std::vector<std::set<std::string>> keys;
    auto cb=[&](int,J::parse_event_t e,J& j) {
        if(e==J::parse_event_t::object_start) keys.emplace_back();
        if(e==J::parse_event_t::object_end) keys.pop_back();
        if(e==J::parse_event_t::key)
            require(keys.back().insert(j.get<std::string>()).second,"duplicate key "+j.dump());
        return true;
    };
    return J::parse(f,cb);
}
static void fields(const J& j,const std::set<std::string>& names) {
    require(j.is_object(),"expected JSON object");
    for(auto& item:j.items()) require(names.count(item.key()),"unknown key "+item.key());
}
static double number(const J& j,const std::string& key,bool positive=true) {
    const auto& x=j.at(key);
    require(x.is_number() && std::isfinite(x.get<double>()) && (!positive||x>0),"invalid "+key);
    return x.get<double>();
}
static int count(double length,double h) {
    double n=length/h;
    require(n>=1 && n<1e7 && std::abs(n-std::round(n))<1e-8,"non-integral or invalid seed count");
    return int(std::round(n));
}
Case load_case(const std::string& directory,const std::string& name,double dp,double dtMax) {
    bool square=name=="rotating_square", wave=name=="standing_wave", tank=name=="sloshing",
         channel=name=="channel", dam=name=="dam_break", hydro=name=="hydrostatic";
    require(square||wave||tank||channel||dam||hydro,"unknown case");
    auto j=read_json(directory+"/defaults.json");
    auto input=read_json(directory+"/"+name+".json");
    fields(j,{"schema","spatial","time","ppe","shift","output"});
    fields(input,{"case","dp_m","rho_kg_m3","nu_m2_s","gravity_m_s2","geometry","wall",
                  "dt_max_s","end_s","spatial","time","ppe","shift","output"});
    require(input.at("case")==name && j.at("schema")==1,"case or schema mismatch");
    j.merge_patch(input);
    if(dp>0) j["dp_m"]=dp;
    if(dtMax>0) j["dt_max_s"]=dtMax;
    const auto& g=j.at("geometry");
    const auto& sp=j.at("spatial");
    const auto& time=j.at("time");
    const auto& ppe=j.at("ppe");
    fields(sp,{"support_over_dp","retry_support_over_dp","arc_bins","arc_run",
               "arc_radii_over_dp","bias_warning","lap_ratio_warning","surface_mode","scan_radius_over_dp","cone_half_angle_deg","count_ratio","disk_run","light_bins","light_radius_over_dp","light_gap_deg","light_angle_deg","confirm_radius_over_dp","impact_limiter"});
    fields(time,{"cfl","viscous_factor","acceleration_factor","max_growth","max_retries"});
    fields(ppe,{"rtol","atol_scaled_rms","max_iterations","recompute_every"});
    fields(j.at("shift"),{"mode","lambda","limit_over_dp","repulsion","wall","tensor_gain"});
    fields(j.at("output"),{"stats_every_steps","flush_every_steps","field_period_s"});
    std::set<std::string> geometry{"width_m","height_m","water_depth_m"};
    if(square) geometry={"side_m","omega_rad_s"};
    if(channel) geometry={"width_m","height_m","inlet_mean_m_s","outlet_pa","section_x_m"};
    if(wave) geometry.insert({"amplitude_m","gauge_x_m"});
    if(tank) geometry.insert({"displacement_m","omega_ratio","gauge_x_m"});
    if(dam) geometry.insert({"column_width_m","gauge_x_m","probe_y_m","probe_diameter_m"});
    if(channel && g.contains("decay_mode_m_s"))geometry.insert("decay_mode_m_s");
    if(hydro && g.contains("velocity_perturbation_m_s"))geometry.insert("velocity_perturbation_m_s");
    fields(g,geometry);
    for(auto& k:geometry) require(g.contains(k),"missing geometry."+k);
    Case c;
    c.name=name;
    c.h=number(j,"dp_m"); c.rho=number(j,"rho_kg_m3");
    double nu=number(j,"nu_m2_s",false);
    require(nu>=0,"negative viscosity");
    require((square && j.at("wall")=="none") || (!square && (j.at("wall")=="slip"||j.at("wall")=="no_slip")),"wall type");
    const auto& a=j.at("gravity_m_s2");
    require(a.is_array() && a.size()==2 && a[0].is_number() && a[1].is_number(),"gravity");
    c.gx=a[0]; c.gy=a[1];
    require(!square||nu==0,"rotating square requires zero viscosity");
    require(c.gx==0 && ((square||channel)? c.gy==0:c.gy<0),"incompatible gravity");
    c.support=number(sp,"support_over_dp"); c.expanded=number(sp,"retry_support_over_dp");
    require(c.support>=2 && c.expanded>=c.support && c.expanded<=8,"support radius");
    c.control.rtol=number(ppe,"rtol"); c.control.atol=number(ppe,"atol_scaled_rms");
    require(c.control.rtol<1 && c.control.atol<1,"invalid linear tolerances");
    for(auto k:{"max_iterations","recompute_every"})
        require(ppe.at(k).is_number_integer() && number(ppe,k)<=10000000,"iteration count");
    c.control.limit=ppe.at("max_iterations"); c.control.recheck=ppe.at("recompute_every");
    double w=number(g,square?"side_m":"width_m");
    double height=square?w:number(g,"height_m");
    double H=(channel||square)?height:number(g,"water_depth_m");
    double L=dam?number(g,"column_width_m"):w;
    require(H<=height && L<=w,"fluid extends outside domain");
    double omega=square?number(g,"omega_rad_s"):0;
    double U=channel?number(g,"inlet_mean_m_s"):0;
    double mode=channel&&g.contains("decay_mode_m_s")?number(g,"decay_mode_m_s"):0;
    double kick=hydro&&g.contains("velocity_perturbation_m_s")?number(g,"velocity_perturbation_m_s"):0;
    double amp=wave?number(g,"amplitude_m"):0;
    require(!wave || amp<std::min(H,height-H),"invalid wave amplitude");
    if(dam) number(g,"probe_diameter_m");
    if(channel) number(g,"outlet_pa",false);
    for(auto k:{"gauge_x_m","probe_y_m","section_x_m"}) if(g.contains(k)){
        require(g[k].is_array(),"invalid probes");
        for(auto& x:g[k]) require(x.is_number() && x>0 && x<(std::string(k)=="probe_y_m"?height:w),"probe outside tank");
    }
    constexpr double pi=3.14159265358979323846;
    if(tank) c.gx=-number(g,"displacement_m")*std::pow(number(g,"omega_ratio"),2)*
                       (-c.gy)*pi/w*std::tanh(pi*H/w);
    c.scale=square?c.rho*omega*omega*w*w:channel?12*c.rho*nu*U*w/(H*H):c.rho*(-c.gy)*H;
    require(std::isfinite(c.scale)&&c.scale>0,"invalid pressure scale");
    int nx=count(L,c.h)+int(square),ny=count(H,c.h)+int(square);
    require(nx>=4 && ny>=4 && 1LL*nx*ny<2147483647 && std::max(w,height)/c.h<1e7,"invalid particle count");
    auto& f=c.cloud;
    double vmax=0;
    for(int iy=0;iy<ny;++iy) for(int ix=0;ix<nx;++ix) {
        double x=square?ix*c.h-w/2:(ix+.5)*c.h;
        double jac=wave?1+amp*std::cos(pi*x/w)/H:1;
        double y=square?iy*c.h-H/2:(iy+.5)*c.h*jac;
        bool endx=ix==0||ix==nx-1, endy=iy==0||iy==ny-1;
        double u=square?omega*y:channel?6*U*(y/H)*(1-y/H)+mode*std::sin(pi*y/H):0;
        double v=square?-omega*x:(ix==nx/2&&iy==ny-1?kick:0);
        f.id.push_back(f.x.size());
        f.x.push_back(x); f.y.push_back(y); f.u.push_back(u); f.v.push_back(v);
        f.area.push_back(c.h*c.h*jac*(square&&endx?.5:1)*(square&&endy?.5:1));
        f.surface.push_back(square?(endx||endy):!channel&&(iy==ny-1||(dam&&ix==nx-1)));
        vmax=std::max(vmax,std::hypot(u,v));
    }
    // Each finite face has one layer of midpoint samples; the normal points out of the liquid.
    auto face=[&](Segment s,double ax,double ay) {
        int id=int(f.segments.size());
        f.segments.push_back(s);
        double dx=s.bx-s.ax,dy=s.by-s.ay,len=std::hypot(dx,dy);
        int n=int(std::ceil(len/c.h-1e-12));
        for(int k=0;k<n;++k){
            double t=(k+.5)/n;
            f.walls.push_back({s.ax+dx*t,s.ay+dy*t,ax,ay,len/n,id});
        }
    };
    if(!square){
        face({0,0,w,0},0,-1);
        if(channel){
            face({0,height,w,height},0,1);
            for(int k=0;k<ny;++k){
                double y=(k+.5)*c.h;
                f.walls.push_back({0,y,-1,0,c.h,2,1});
                f.walls.push_back({w,y,1,0,c.h,3,2});
            }
        }
        else {face({0,0,0,height},-1,0); face({w,0,w,height},1,0);}
    }
    c.dt=std::min(number(j,"dt_max_s"),number(j,"end_s"));
    if(vmax>0) c.dt=std::min(c.dt,number(time,"cfl")*c.h/vmax);
    if(nu>0) c.dt=std::min(c.dt,number(time,"viscous_factor")*c.h*c.h/nu);
    if(std::hypot(c.gx,c.gy)>0) c.dt=std::min(c.dt,number(time,"acceleration_factor")*
                                               std::sqrt(c.h/std::hypot(c.gx,c.gy)));
    auto& z=c.cfg;
    z.end=number(j,"end_s"); z.dtMax=number(j,"dt_max_s");
    z.cfl=number(time,"cfl"); z.visc=number(time,"viscous_factor");
    z.accel=number(time,"acceleration_factor"); z.growth=number(time,"max_growth");
    require(z.growth>=1 && z.cfl<=.5,"invalid growth or CFL");
    require(time.at("max_retries").is_number_integer() && time.at("max_retries")>=0 &&
            time.at("max_retries")<=12,"bad retry count");
    z.retries=time.at("max_retries");
    z.nu=nu; z.width=w; z.height=height; z.depth=H; z.channel=channel; z.inlet=U;
    z.mode0=z.modeNow=z.modeNext=mode;
    z.rough=sp.value("impact_limiter",dam);
    z.slip=j.at("wall")=="slip"; z.openTank=!square&&!channel;
    if(channel) z.outlet=g.at("outlet_pa");
    if(tank) {
        z.amplitude=g.at("displacement_m");
        z.omega=number(g,"omega_ratio")*std::sqrt(-c.gy*pi/w*std::tanh(pi*H/w));
    }
    if(dam) {
        c.probeDiameter=number(g,"probe_diameter_m");
        c.probes=g.at("probe_y_m").get<Vec>();
    }
    if(g.contains("gauge_x_m"))c.gauges=g.at("gauge_x_m").get<Vec>();
    if(channel)c.gauges=g.at("section_x_m").get<Vec>();
    require(sp.at("arc_bins")==32 && sp.at("arc_run").is_number_integer() &&
            sp.at("arc_run")>0 && sp.at("arc_run")<=32,"invalid ARC discretization");
    z.run=sp.at("arc_run");
    auto radii=sp.at("arc_radii_over_dp").get<Vec>();
    require(radii.size()==2 && radii[0]>radii[1] && radii[1]>0 && 2*radii[0]<=c.support,"invalid ARC radii");
    z.strong=radii[0]; z.weak=radii[1];
    auto method=sp.value("surface_mode",std::string("legacy"));
    if(sp.contains("scan_radius_over_dp"))z.scanRadius=number(sp,"scan_radius_over_dp");
    if(sp.contains("cone_half_angle_deg"))z.coneAngle=number(sp,"cone_half_angle_deg");
    if(sp.contains("count_ratio"))z.countRatio=number(sp,"count_ratio");
    if(sp.contains("disk_run")){
        require(sp.at("disk_run").is_number_integer()&&number(sp,"disk_run")<=32,"invalid disk run");
        z.diskRun=sp.at("disk_run");
    }
    if(sp.contains("light_bins")){
        require(sp.at("light_bins").is_number_integer()&&number(sp,"light_bins")<=360,"invalid light bins");
        z.lightBins=sp.at("light_bins");
    }
    if(sp.contains("light_radius_over_dp"))z.lightRadius=number(sp,"light_radius_over_dp");
    if(sp.contains("light_gap_deg"))z.lightGap=number(sp,"light_gap_deg");
    if(sp.contains("light_angle_deg"))z.lightAngle=number(sp,"light_angle_deg");
    configure_surface(z,method,c.expanded);
    if(sp.contains("confirm_radius_over_dp"))z.confirmRadius=number(sp,"confirm_radius_over_dp");
    z.bias=number(sp,"bias_warning"); z.ratio=number(sp,"lap_ratio_warning");
    const auto& shift=j.at("shift");
    require(shift.at("mode")=="off" || shift.at("mode")=="zoned" || shift.at("mode")=="regular" || shift.at("mode")=="tensor","invalid shift mode");
    z.tensor=shift.at("mode")=="tensor";
    z.regular=z.tensor||shift.at("mode")=="regular";
    if(shift.contains("wall")){
        require(shift.at("wall")=="locked"||shift.at("wall")=="unilateral"||shift.at("wall")=="guarded"||shift.at("wall")=="clearance","invalid shift wall");
        z.clearanceShift=shift.at("wall")=="clearance";
        z.protectWall=shift.at("wall")=="guarded";
        z.unilateral=z.protectWall||shift.at("wall")=="unilateral";
    }
    if(shift.contains("tensor_gain"))z.tensorGain=number(shift,"tensor_gain",false);
    require(z.tensorGain>=0&&z.tensorGain<=.2,"invalid tensor gain");
    z.shift=shift.at("mode")!="off";
    if(shift.contains("repulsion"))z.repulsion=number(shift,"repulsion");
    require(z.repulsion<=.5,"invalid repulsion");
    z.lambda=number(shift,"lambda",false); z.cap=number(shift,"limit_over_dp");
    require(z.lambda>=0 && z.cap<=.2,"invalid shift controls");
    auto output=j.at("output");
    z.period=number(output,"field_period_s",false);
    require(z.period>=0,"negative field period");
    for(auto k:{"stats_every_steps","flush_every_steps"})
        require(output.at(k).is_number_integer() && number(output,k)<1e8,"bad output cadence");
    z.flush=output.at("flush_every_steps"); z.stride=output.at("stats_every_steps");
    c.json=j.dump(2);
    return c;
}
}
