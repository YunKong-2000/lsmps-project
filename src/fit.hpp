#pragma once
#include "grid.hpp"
namespace ls {
template<int N> struct Fit {
    double a[N][N]{},scale[N]{};
    LS_HD void add(const double* row,double w){
        for(int i=0;i<N;++i) for(int j=0;j<=i;++j) a[i][j]+=w*row[i]*row[j];
    }
    LS_HD bool factor(){
        for(int i=0;i<N;++i){
            if(!(a[i][i]>1.e-26)) return false;
            scale[i]=1./sqrt(a[i][i]);
        }
        for(int i=0;i<N;++i) for(int j=0;j<=i;++j){
            double d=a[i][j]*scale[i]*scale[j];
            for(int k=0;k<j;++k) d-=a[i][k]*a[j][k];
            if(i==j && !(d>1.e-10)) return false;
            a[i][j]=i==j?sqrt(d):d/a[j][j];
        }
        return true;
    }
    LS_HD void solve(double* b) const {
        for(int i=0;i<N;++i){
            b[i]*=scale[i];
            for(int j=0;j<i;++j) b[i]-=a[i][j]*b[j];
            b[i]/=a[i][i];
        }
        for(int i=N-1;i>=0;--i){
            for(int j=i+1;j<N;++j) b[i]-=a[j][i]*b[j];
            b[i]/=a[i][i];
        }
        for(int i=0;i<N;++i) b[i]*=scale[i];
    }
};
struct Stencil {
    Points q;
    const Wall* wall;
    const int *off,*idx;
    double h,base,expanded,wetHeight=1.e300;
    const int* wet=nullptr;
    LS_HD double observation(int i,int j,double radius,bool flux,double* B) const {
        // M2 knows the flat initial waterline. Do not use dry side-wall
        // constraints above it, even when their samples are inside the ball.
        if(j>=q.fluid && (q.y[j]>wetHeight || (wet && !wet[j-q.fluid]))) return 0;
        double x=(q.x[j]-q.x[i])/h,y=(q.y[j]-q.y[i])/h;
        double dist=sqrt(x*x+y*y);
        if(dist>=radius) return 0;
        if(flux && j>=q.fluid && wall[j-q.fluid].kind!=2){
            Wall w=wall[j-q.fluid];
            B[0]=w.nx; B[1]=w.ny; B[2]=2*x*w.nx; B[3]=y*w.nx+x*w.ny; B[4]=2*y*w.ny;
        }else{
            B[0]=x; B[1]=y; B[2]=x*x; B[3]=x*y; B[4]=y*y;
        }
        double t=1-dist/radius;
        return t*t;
    }
    // Fit a constant and linear terms to fluid velocities for a wall trace.
    LS_HD bool trace(int i,double rad,const double* u,const double* v,double& ux,double& uy) const {
        Fit<3> m{};
        double a[3]{},b[3]{};
        for(int k=off[i];k<off[i+1];++k){
            int j=idx[k]; if(j>=q.fluid) continue;
            double x=(q.x[j]-q.x[i])/h,y=(q.y[j]-q.y[i])/h;
            double t=1-sqrt(x*x+y*y)/rad;
            if(t<=0) continue;
            double B[3]={1,x,y};
            m.add(B,t*t);
            for(int d=0;d<3;++d){a[d]+=t*t*B[d]*u[j];b[d]+=t*t*B[d]*v[j];}
        }
        if(!m.factor()) return false;
        m.solve(a);m.solve(b);
        ux=a[0];uy=b[0];
        return true;
    }
    LS_HD bool factor(int i,double rad,bool flux,Fit<5>& f) const {
        for(int k=off[i];k<off[i+1];++k){
            int j=idx[k];
            double B[5];
            double w=observation(i,j,rad,flux,B);
            if(w>0) f.add(B,w);
        }
        return f.factor();
    }
    // Derivative coefficients are dimensionless; known Neumann data use h*q.
    LS_HD bool weights(int i,double rad,double* lx,double* ly,double* lap) const {
        Fit<5> f{};
        if(!factor(i,rad,true,f)) return false;
        double gx[5]={1},gy[5]={0,1},L[5]={0,0,2,0,2};
        f.solve(gx);f.solve(gy);f.solve(L);
        double check[3][5]{};
        for(int k=off[i];k<off[i+1];++k){
            double B[5],w=observation(i,idx[k],rad,true,B);
            double ax=0,ay=0,b=0;
            if(w>0){
                for(int d=0;d<5;++d){ax+=w*B[d]*gx[d];ay+=w*B[d]*gy[d];b+=w*B[d]*L[d];}
                for(int d=0;d<5;++d){check[0][d]+=ax*B[d];check[1][d]+=ay*B[d];check[2][d]+=b*B[d];}
            }
            lx[k]=ax; ly[k]=ay; lap[k]=b;
        }
        for(int d=0;d<5;++d){
            if(!(fabs(check[0][d]-(d==0))<=1.e-8 && fabs(check[1][d]-(d==1))<=1.e-8 &&
                fabs(check[2][d]-2*(d==2||d==4))<=1.e-8)) return false;
        }
        return true;
    }
    LS_HD bool divergence(int i,double rad,const double* u,const double* v,double& div) const {
        Fit<5> f{};
        double a[5]{},b[5]{};
        for(int k=off[i];k<off[i+1];++k){
            int j=idx[k];
            double B[5],w=observation(i,j,rad,false,B);
            if(w<=0) continue;
            f.add(B,w);
            for(int d=0;d<5;++d){a[d]+=w*B[d]*(u[j]-u[i]);b[d]+=w*B[d]*(v[j]-v[i]);}
        }
        if(!f.factor()) return false;
        f.solve(a);f.solve(b);
        div=(a[0]+b[1])/h;
        return true;
    }
};
}
