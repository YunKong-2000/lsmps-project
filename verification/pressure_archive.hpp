#pragma once
#include "model.hpp"
#include <fstream>
#include <cmath>
namespace ls::replay {
struct Frame {
    std::uint64_t step;
    double t,dt;
    Vec x,y,u,v,p,d,dp,dr,da,du,dv,bu,bv,X,Y,U,V,q;
    Ind fs,splash,order,guard;
    void read(std::istream& in,int n,int nw){
        in.read(reinterpret_cast<char*>(&step),8);
        in.read(reinterpret_cast<char*>(&t),8);
        in.read(reinterpret_cast<char*>(&dt),8);
        for(Vec* a:{&x,&y,&u,&v,&p,&d,&dp,&dr,&da,&du,&dv,&bu,&bv,&X,&Y,&U,&V}){
            a->resize(n);in.read(reinterpret_cast<char*>(a->data()),n*8);
        }
        for(Ind* a:{&fs,&splash,&order,&guard}){
            a->resize(n);in.read(reinterpret_cast<char*>(a->data()),n*4);
        }
        q.resize(nw);in.read(reinterpret_cast<char*>(q.data()),nw*8);
    }
};
inline double probe(const Frame& f,const Vec& p,double h,double width,double diameter){
    double a=0,b=0,d=0,g=0,j=0;
    bool supported=false;
    for(size_t i=0;i<p.size();++i)if(!f.splash[i]){
        double x=(width-f.x[i])/h,y=fabs(f.y[i]-.003);
        supported|=x<1.5&&y<.5*diameter+h;
        double w=fmax(0.,1-x/3.)*fmax(0.,1-y/(.5*diameter+1.5*h));
        a+=w;b+=w*x;d+=w*x*x;g+=w*p[i];j+=w*p[i]*x;
    }
    double det=a*d-b*b;
    return supported&&det>.05*a*a?(g*d-j*b)/det:NAN;
}
}
