#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <stdexcept>
namespace ls {
using Vec=std::vector<double>;
using Ind=std::vector<int>;
struct Error : std::runtime_error {
    int code;
    Error(int c,const std::string& s): std::runtime_error(s),code(c){}
};
struct Wall {
    double x,y,nx,ny,length;
    int face;
    int kind=0;  // 0 solid, 1 velocity inlet, 2 pressure outlet
};
struct Segment { double ax,ay,bx,by; };
struct Cloud {
    Vec x,y,u,v,area;
    Ind surface,splash;
    std::vector<std::uint64_t> id;
    std::vector<Wall> walls;
    std::vector<Segment> segments;
};
struct Control {
    double rtol=1e-9,atol=1e-12;
    int limit=1500,recheck=25;
};
enum class Remap { Taylor, None, Momentum, Kinetic, Mechanical };
enum class WallDivergence { Independent, Edge, Affine };
enum class Detector { Arc, Count, Cone, Disk, Sector, Shibata };
struct Settings {
    WallDivergence wallDiv=WallDivergence::Independent;
    Detector detector=Detector::Arc;
    double scanRadius=2.1,coneAngle=55.,coneCos=0.,countRatio=.8;
    double lightRadius=.5,lightGap=15.,lightAngle=60.;
    int lightBins=360;
    int diskRun=3,referenceCount=0;
    double end=0,dtMax=0,cfl=0,visc=0,accel=0,growth=0,nu=0;
    double strong=.95,weak=.85,bias=2,ratio=.25,lambda=0,cap=0;
    double width=0,height=0,depth=0,omega=0,amplitude=0,inlet=0,outlet=0,period=0;
    int run=3,retries=4,flush=10,stride=1;
    double filter=.1,confirmRadius=1.25,repulsion=.25;
    bool confirm=false,regular=false,tensor=false,unilateral=false,protectWall=false;
    bool clearanceShift=false;
    bool predictShift=false,slideShift=false;
    bool geometricPressure=false,radialPressure=false;
    double adaptiveCap=0,volumeShift=0;
    double tensorGain=.02,shiftTime=0;
    Remap remap=Remap::Taylor;
    bool freezeSurface=false,shiftAudit=false;
    double mode0=0,modeNow=0,modeNext=0;
    double viscosityPair=0;
    int projectionIters=0,adjointIters=0;
    double wallWeight=.25;
    bool surfaceRows=true;
    bool splash=false,rankRepair=false;
    bool coupled=false,typeB=false,ddc=false,smooth=false;
    bool trace=false;
    bool rough=false;
    bool dynamic=false,shift=false,slip=false,channel=false,openTank=false;
};
inline const char* surface_name(const Settings& z){
    if(z.detector==Detector::Count)return "count";
    if(z.detector==Detector::Cone)return "cone";
    if(z.detector==Detector::Sector)return "sector";
    if(z.detector==Detector::Shibata)return "shibata";
    if(z.detector==Detector::Disk)return "disk";
    return z.confirm?"verified":"legacy";
}
void configure_surface(Settings&,const std::string&,double);
struct Case {
    std::string name, json;
    double h=0,rho=0,dt=0,gx=0,gy=0,scale=1,support=3.1,expanded=3.8;
    Control control;
    Settings cfg;
    Vec previousPressure,probes,gauges;
    double probeDiameter=0;
    Cloud cloud;
};
struct Report {
    int iterations=0,restarts=0;
    double initial=0,residual=0,tolerance=0;
};
// Borrowed FP64 CSR in backend memory. Unknowns and RHS are scaled by P0.
// Non-owning views are valid for the duration of solve() only.
struct CsrView {
    int n,nnz;
    const int *ptr,*col;
    const double *val;
};
struct LinearSolver {
    virtual ~LinearSolver()=default;
    virtual Report solve(CsrView a,const double* rhs,double* x,Control ctl)=0;
};
struct ProjectionReport {
    int iterations=0,skipped=0;
    bool converged=false;
    double before=0,after=0,maxChange=0,energy=0;
};
struct Result {
    ProjectionReport repair;
    Report volumeSolve;
    double predictorKE=0,projectedKE=0,correctionKE=0,lineScale=1;
    Vec ppeDiv;
    int radialSites=0,raisedSites=0,slideSites=0,volumeSites=0,closePairs=0,tightPairs=0;
    double minAfter=0;
    Vec divPressure,divRepair,deltaX,deltaY;
    Vec xp,yp,up,vp,pressure,u,v,x,y,div,divAfter;
    Ind row,ptr,col,offset,neighbor;
    Vec val,rhs;
    Vec wx,wy,beta,wallDV,projectU,projectV;
    double pairDE=0;
    Report report;
    int expanded=0,risks=0,lowOrder=0,contacts=0;
    int tensorSites=0,wallDepartures=0,coverageStops=0;
    Vec beforeX,beforeY,beforeU,beforeV;
    double shiftPx=0,shiftPy=0,shiftL=0,shiftPotential=0,shiftPath=0,shiftScale=0;
    bool shiftRejected=false;
    double shiftMax=0,shiftEnergy=0,impulse=0,minGap=0,shiftMomentum=0;
    Ind splash,fitStatus,operators;
    Vec localDU,localDV,ddcScale,smoothDU,smoothDV;
    Ind surface,risk,order,guard,provisional;
    Vec bias,ratio,normalFlux;
    std::vector<unsigned> arcs,litBins;
};
struct Device {
    std::string name,uuid,arch,backend;
    int driver=0,runtime=0;
    std::uint64_t freeBytes=0;
};
Case load_case(const std::string& directory,const std::string& name,double dp,double dtMax);
Device device();
std::unique_ptr<LinearSolver> make_native();
Result project(const Case&,bool dump,LinearSolver* alternate=nullptr);
void self_test();
void accuracy(const std::string& directory);
void redistribute(const Case&,Result&,LinearSolver* solver=nullptr);
}
