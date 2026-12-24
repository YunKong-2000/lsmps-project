#pragma once
#include "backend.hpp"
namespace ls {
struct Points {
    int fluid,total;
    const double *x,*y;
    const Segment* segments;
    int faces;
    LS_HD bool visible(int i,int j) const {
        double dx=x[j]-x[i],dy=y[j]-y[i];
        for(int k=0;k<faces;++k){
            Segment s=segments[k];
            double ex=s.bx-s.ax,ey=s.by-s.ay,den=dx*ey-dy*ex;
            if(den==0) continue;
            double ax=s.ax-x[i],ay=s.ay-y[i];
            double t=(ax*ey-ay*ex)/den, u=(ax*dy-ay*dx)/den;
            // Allow the wall sample at the endpoint, not a neighbor behind a wall.
            if(t>1e-12 && t<1-1e-12 && u>=-1e-12 && u<=1+1e-12) return false;
        }
        return true;
    }
};
struct Cells {
    double x0,y0,width;
    int nx,ny;
    LS_HD int key(double x,double y) const {
        int a=int(floor((x-x0)/width)),b=int(floor((y-y0)/width));
        return (a>=0&&a<nx&&b>=0&&b<ny)?b*nx+a:-1;
    }
};
struct GridView {
    Cells cells;
    Points q;
    const int *begin,*end,*sorted;
    LS_HD int visit(int i,int* list) const {
        int key=cells.key(q.x[i],q.y[i]),n=0;
        for(int y=key/cells.nx-1;y<=key/cells.nx+1;++y)
        for(int x=key%cells.nx-1;x<=key%cells.nx+1;++x) {
            if(x<0||x>=cells.nx||y<0||y>=cells.ny) continue;
            int k=y*cells.nx+x;
            for(int r=begin[k];r<end[k];++r){
                int j=sorted[r];
                if(j==i) continue;
                double dx=q.x[j]-q.x[i],dy=q.y[j]-q.y[i];
                if(dx*dx+dy*dy>=cells.width*cells.width || !q.visible(i,j)) continue;
                if(list) list[n]=j;
                ++n;
            }
        }
        return n;
    }
};
struct Adjacency {I offset,index;};
inline Adjacency neighbors(Points q,Cells cells){
    int count=cells.nx*cells.ny;
    I keys(q.total),sorted(q.total),order(q.total),first(count),last(count);
    I invalid(Ind{0});
    auto key=keys.p,b=first.p,e=last.p,ks=sorted.p,error=invalid.p;
    each(q.total,LS_FOR(int i){
        key[i]=cells.key(q.x[i],q.y[i]);
        if(key[i]<0){
#ifdef __CUDA_ARCH__
            atomicExch(error,1);
#else
            *error=1;
#endif
        }
    });
    if(invalid.at(0)) throw Error(4,"particle outside search grid");
    sort_pairs(keys,sorted,order);
    each(count,LS_FOR(int i){b[i]=e[i]=0;});
    each(q.total,LS_FOR(int i){
        if(!i || ks[i-1]!=ks[i]) b[ks[i]]=i;
        if(i+1==q.total || ks[i+1]!=ks[i]) e[ks[i]]=i+1;
    });
    GridView grid{cells,q,b,e,order.p};
    I sizes(q.total),off(q.total+1);
    auto num=sizes.p,ptr=off.p;
    each(q.total,LS_FOR(int i){num[i]=grid.visit(i,nullptr);});
    I list(offsets(sizes,off));
    auto col=list.p;
    each(q.total,LS_FOR(int i){if(num[i]) grid.visit(i,col+ptr[i]);});
    return {std::move(off),std::move(list)};
}
}
