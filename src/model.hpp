#pragma once
#include <cstdint>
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
};
struct Segment { double ax,ay,bx,by; };
struct Cloud {
    Vec x,y,u,v,area;
    Ind surface;
    std::vector<std::uint64_t> id;
    std::vector<Wall> walls;
    std::vector<Segment> segments;
};
struct Control {
    double rtol=1e-9,atol=1e-12;
    int limit=1500,recheck=25;
};
struct Case {
    std::string name, json;
    double h=0,rho=0,dt=0,gx=0,gy=0,scale=1,support=3.1,expanded=3.8;
    Control control;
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
struct Result {
    Vec xp,yp,up,vp,pressure,u,v,x,y,div,divAfter;
    Ind row,ptr,col,offset,neighbor;
    Vec val,rhs;
    Report report;
    int expanded=0;
};
struct Device {
    std::string name,uuid,arch,backend;
    int driver=0,runtime=0;
    std::uint64_t freeBytes=0;
};
Case load_case(const std::string& directory,const std::string& name,double dp,double dtMax);
Device device();
Result project(const Case&,bool dump,LinearSolver* alternate=nullptr);
void self_test();
}
