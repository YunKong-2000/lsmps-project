#pragma once
#include "dynamic.hpp"

namespace ls {
// Experimental pressure-label check for the downstream bottom corner.
// Within an 8h square in wall coordinates (X=width-x, Y=y), retain gas
// reachable from either open edge. Never flood across the two solid edges.
struct CornerGas {
    unsigned open[32];
    LS_HD static unsigned grow(unsigned x){return x|(x<<1)|(x>>1);}
    LS_HD void build(Stencil st,double width,double radius){
        unsigned empty[32];
        for(int b=0;b<32;++b)empty[b]=~0u;
        for(int i=0;i<st.q.fluid;++i){
            double x=(width-st.q.x[i])/st.h,y=st.q.y[i]/st.h;
            if(x>8+radius||y>8+radius||st.detached(i))continue;
            int a0=int(fmax(0.,floor(4*(x-radius)))),a1=int(fmin(31.,floor(4*(x+radius))));
            int b0=int(fmax(0.,floor(4*(y-radius)))),b1=int(fmin(31.,floor(4*(y+radius))));
            for(int b=b0;b<=b1;++b)for(int a=a0;a<=a1;++a){
                double dx=(a+.5)*.25-x,dy=(b+.5)*.25-y;
                if(dx*dx+dy*dy<=radius*radius)empty[b]&=~(1u<<a);
            }
        }
        for(int b=0;b<32;++b)open[b]=empty[b]&(b==31?~0u:1u<<31);
        for(int iter=0;iter<1024;++iter){
            bool changed=false;
            for(int b=31;b>=0;--b){
                unsigned near=open[b];
                if(b<31)near|=open[b+1];
                if(b>0)near|=open[b-1];
                unsigned next=grow(near)&empty[b];
                changed|=next!=open[b];
                open[b]=next;
            }
            if(!changed)break;
        }
    }
    LS_HD bool reaches(double x,double y)const{
        if(x>=8||y>=8)return true;
        // One-cell tolerance against rasterization, including diagonals.
        int a=int(floor(4*x)),b=int(floor(4*y));
        if(a<0||b<0)return false;
        for(int k=b-1;k<=b+1;++k)
            if(k>=0&&k<32&&(grow(open[k])&(1u<<a)))return true;
        return false;
    }
    // Reference wet radius remains 1.15h. In the same bounded corner
    // patch, bridge only enclosed one-sample gaps between two wetted faces.
    // Bit order follows walls.csv restricted to the 3h corner.
    LS_HD unsigned extend_wall(Stencil st,double width,int* wet) const {
        auto q=st.q;
        bool bottom=false,side=false;
        for(int j=0;j<q.total-q.fluid;++j){
            if(!wet[j])continue;
            auto w=st.wall[j];
            double x=(width-w.x)/st.h,y=w.y/st.h;
            bottom|=w.ny<0&&x>=2&&x<5;
            side|=w.nx>0&&y>=2&&y<5;
        }
        if(!(bottom&&side))return 0;
        unsigned bits=0,bit=1;
        for(int j=0;j<q.total-q.fluid;++j){
            auto w=st.wall[j];
            double x=(width-w.x)/st.h,y=w.y/st.h;
            if(x>3||y>3)continue;
            if(!wet[j]&&!reaches(x,y)){
                int i=q.fluid+j;
                for(int k=st.off[i];k<st.off[i+1];++k){
                    int t=st.idx[k];
                    if(t>=q.fluid||st.detached(t))continue;
                    double a=(q.x[t]-w.x)/st.h,b=(q.y[t]-w.y)/st.h;
                    if(a*a+b*b<1.6*1.6){wet[j]=1;bits|=bit;break;}
                }
            }
            bit<<=1;
        }
        return bits;
    }
    LS_HD bool enclosed(double x,double y,unsigned arc,double R,const Directions& d)const{
        if(x<0||x>3||y<0||y>3||!arc)return false;
        for(int k=0;k<32;++k)if(arc&(1u<<k))
            if(reaches(x-R*d.x[k],y+R*d.y[k]))return false;
        return true;
    }
};
}
