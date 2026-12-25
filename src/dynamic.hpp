#pragma once
#include "fit.hpp"
#include "tensor_shift.hpp"
#include "remap.hpp"
#include "shift_control.hpp"

namespace ls {
// Discretize the two probe circles with the same 32 directions. Wall
// intersection and fluid coverage are applied independently to every bit.
struct Directions {
    double x[32],y[32];
};
inline Directions directions(double phase=0){
    Directions d{};
    for(int k=0;k<32;++k){
        double a=(k+phase)*6.283185307179586/32;
        d.x[k]=std::cos(a);d.y[k]=std::sin(a);
    }
    return d;
}
LS_HD inline unsigned starts(unsigned mask,int run){
    unsigned ok=mask;
    for(int r=1;r<run;++r)ok&=(mask>>r)|(mask<<(32-r));
    return ok;
}
LS_HD inline bool crosses(Segment s,double x,double y,double dx,double dy){
    double ex=s.bx-s.ax,ey=s.by-s.ay,den=dx*ey-dy*ex;
    if(den==0)return false;
    double a=s.ax-x,b=s.ay-y,t=(a*ey-b*ex)/den,u=(a*dy-b*dx)/den;
    return t>0 && t<=1+1.e-12 && u>=-1e-12 && u<=1+1e-12;
}
LS_HD inline unsigned exposure(Stencil st,int i,double radius,const Directions& d){
    auto q=st.q;
    double R=st.h*radius;
    unsigned mask=~0u;
    for(int k=st.off[i];k<st.off[i+1] && mask;++k){
        int j=st.idx[k]; if(j>=q.fluid||st.detached(j))continue;
        double dx=q.x[j]-q.x[i],dy=q.y[j]-q.y[i],r2=dx*dx+dy*dy;
        if(r2>4*R*R)continue;
        for(int a=0;a<32;++a)if(2*R*(dx*d.x[a]+dy*d.y[a])>=r2-1.e-12*R*R) mask&=~(1u<<a);
    }
    for(int a=0;a<32;++a)if(mask&(1u<<a)){
        for(int b=0;b<q.faces;++b)
            if(crosses(q.segments[b],q.x[i],q.y[i],R*d.x[a],R*d.y[a]))mask&=~(1u<<a);
    }
    return mask;
}
// A local gap in an anisotropic cloud can look like air. Require the
// same open direction to survive a wider empty-disk test as well.
LS_HD inline unsigned confirm_arc(Stencil st,int i,unsigned bits,Settings z,const Directions& d){
    if(!z.confirm||!bits)return bits;
    unsigned open=bits & exposure(st,i,z.confirmRadius,d);
    return starts(open,2)?open:0;
}
// A wall sample and a fluid particle enter with exactly the same geometry.
// The wet mask belongs to the boundary equations only. No wall distance,
// normal, arc history or pressure-fit condition enters these classifiers.
struct SurfaceTest {
    bool surface=false;
    double nx=0,ny=0;
    unsigned open=0;
};
// Shibata et al. (2015), section 3.4.1. Bin k samples the midpoint
// (k+1/2)*360/N. The 12 words are private to a thread, never a grid.
struct LightScreen {
    unsigned shadow[12]{};
    LS_HD void cover(int lo,int hi){
        while(lo<=hi){
            int w=lo/32, last=hi<32*w+31?hi:32*w+31;
            shadow[w]|=(~0u<<(lo%32)) & (~0u>>(31-last%32));
            lo=last+1;
        }
    }
    LS_HD void add(double x,double y,double d,double radius,int n){
        constexpr double tau=6.2831853071795864769;
        double center=atan2(y,x)*n/tau;
        if(center<0)center+=n;
        // At/inside the occluder radius continue with the limiting half-plane.
        double half=asin(fmin(1.,radius/d))*n/tau;
        int lo=int(ceil(center-half-.5-1.e-10));
        int hi=int(floor(center+half-.5+1.e-10));
        if(lo<0){cover(lo+n,n-1);lo=0;}
        if(hi>=n){cover(0,hi-n);hi=n-1;}
        cover(lo,hi);
    }
    LS_HD SurfaceTest evaluate(int n,double gap,double angle) const {
        // Traverse cyclically from a dark bin so a run crossing 0 counts once.
        int first=0;
        while(first<n && !(shadow[first/32]&(1u<<(first%32))))++first;
        if(first==n)return {true,0.,0.,unsigned(n)};
        int run=0,count=0,arcs=0;
        double mid=0;
        for(int step=1;step<=n;++step){
            int k=first+step;
            if(k>=n)k-=n;
            if(!(shadow[k/32]&(1u<<(k%32)))){++run;continue;}
            if(run && 360*run>=gap*n){
                ++arcs;count+=run;mid=k-.5*run;
            }
            run=0;
        }
        bool surface=360*count>angle*n;
        // Same single-open-arc normal convention as the other angular tests.
        if(!surface||arcs!=1)return {surface,0.,0.,unsigned(count)};
        double a=mid*6.2831853071795864769/n;
        return {true,cos(a),sin(a),unsigned(count)};
    }
};
LS_HD inline SurfaceTest light_surface(Stencil st,int i,const Settings& z){
    LightScreen screen{};
    const double r=z.scanRadius*st.h;
    for(int k=st.off[i];k<st.off[i+1];++k){
        int j=st.idx[k];if(st.detached(j))continue;
        double x=st.q.x[j]-st.q.x[i],y=st.q.y[j]-st.q.y[i],d2=x*x+y*y;
        if(d2<r*r && d2>1.e-20*st.h*st.h)
            screen.add(x,y,sqrt(d2),z.lightRadius*st.h,z.lightBins);
    }
    return screen.evaluate(z.lightBins,z.lightGap,z.lightAngle);
}
LS_HD inline SurfaceTest scan_surface(Stencil st,int i,const Settings& z,const Directions& dirs){
    if(z.detector==Detector::Shibata)return light_surface(st,i,z);
    const auto q=st.q;
    const double r=z.scanRadius*st.h;
    int count=0;
    double nx=0,ny=0;
    unsigned bits=~0u;
    const bool sector=z.detector==Detector::Sector;
    for(int k=st.off[i];k<st.off[i+1];++k){
        int j=st.idx[k];if(st.detached(j))continue;
        double x=q.x[j]-q.x[i],y=q.y[j]-q.y[i],d2=x*x+y*y;
        if(d2>=r*r||d2<=1.e-20*st.h*st.h)continue;
        ++count;
        if(z.detector==Detector::Disk||sector){
            // Sector uses a fixed angle; a disk of diameter r instead
            // subtends an angle depending on the neighbor's distance.
            double threshold=sector?z.coneCos*sqrt(d2):d2/r;
            for(int a=0;a<32;++a)
                if(x*dirs.x[a]+y*dirs.y[a]>=threshold-1.e-12*r)bits&=~(1u<<a);
            if(!bits)return {};
        }else{
            double d=sqrt(d2);
            nx-=x/d;ny-=y/d;
        }
    }
    if(z.detector==Detector::Disk||sector){
        int gaps=0;
        for(int a=0;a<32;++a)if(bits&(1u<<a)){
            nx+=dirs.x[a];ny+=dirs.y[a];
            gaps+=!(bits&(1u<<((a+1)%32)));
        }
        double norm=hypot(nx,ny);
        bool unique=gaps==1&&norm>1.e-10;
        return {starts(bits,sector?1:z.diskRun)!=0,unique?nx/norm:0.,unique?ny/norm:0.,bits};
    }
    double norm=hypot(nx,ny);
    bool valid=norm>1.e-10;
    if(valid){nx/=norm;ny/=norm;}else{nx=ny=0.;}
    if(z.detector==Detector::Count)
        return {count<z.countRatio*z.referenceCount,nx,ny,0};
    if(!valid)return {count==0,0.,0.,0};
    for(int k=st.off[i];k<st.off[i+1];++k){
        int j=st.idx[k];if(st.detached(j))continue;
        double x=q.x[j]-q.x[i],y=q.y[j]-q.y[i],d2=x*x+y*y;
        if(d2<r*r&&d2>1.e-20*st.h*st.h&&nx*x+ny*y>=z.coneCos*sqrt(d2))return {};
    }
    return {true,nx,ny,0};
}

// Bounded component search in the visible fluid adjacency at R_exp.
// Stop on discovering a fifth vertex. A long, thin connected arm cannot
// become spray just because the end particle has only one neighbor.
LS_HD inline int small_component(Stencil st,int i){
    int ids[4]={i},count=1;
    for(int l=0;l<count;++l){
        int a=ids[l];
        for(int k=st.off[a];k<st.off[a+1];++k){
            int j=st.idx[k];
            if(j>=st.q.fluid)continue;
            int b=0;
            while(b<count&&ids[b]!=j)++b;
            if(b<count)continue;
            if(count==4)return 0;
            ids[count++]=j;
        }
    }
    return count;
}
inline void classify_splash(Stencil st,int* labels){
    each(st.q.fluid,LS_FOR(int i){labels[i]=small_component(st,i);});
}
// Only the physical wall conditions use a wet/dry mask. The new geometric
// surface tests use all visible samples and never consult this mask.
inline void wet_samples(Stencil st,int* wet){
    each(st.q.total-st.q.fluid,LS_FOR(int s){
        int i=st.q.fluid+s;
        bool hit=st.wall[s].kind!=0;
        for(int k=st.off[i];k<st.off[i+1]&&!hit;++k){
            int j=st.idx[k];if(j>=st.q.fluid||st.detached(j))continue;
            double dx=st.q.x[i]-st.q.x[j],dy=st.q.y[i]-st.q.y[j];
            hit=dx*dx+dy*dy<1.15*1.15*st.h*st.h;
        }
        wet[s]=hit;
    });
}
LS_HD inline bool linear_gradient(Stencil st,int i,double* wx,double* wy,double* lap){
    Fit<2> f{};
    for(int k=st.off[i];k<st.off[i+1];++k){
        double B[5],w=st.observation(i,st.idx[k],st.expanded,true,B);
        if(w>0)f.add(B,w);
    }
    bool ok=f.factor();
    double a[2]={1,0},b[2]={0,1};
    if(ok){f.solve(a);f.solve(b);}
    for(int k=st.off[i];k<st.off[i+1];++k){
        double B[5],w=st.observation(i,st.idx[k],st.expanded,true,B);
        lap[k]=wx[k]=wy[k]=0;
        if(ok&&w>0){
            wx[k]=w*(a[0]*B[0]+a[1]*B[1]);wy[k]=w*(b[0]*B[0]+b[1]*B[1]);
        }
    }
    return ok;
}
// Last-resort graph diffusion for a non-Dirichlet row whose expanded
// quadratic stencil has the wrong sign. This is not a quadratic fit.
// Normalize to reproduce the radial quadratic and compensate the first
// moment along the local wall normals (exact for a flat hydrostatic bed).
LS_HD inline bool rescue_row(Stencil st,int i,double* wx,double* wy,double* L){
    if(!linear_gradient(st,i,wx,wy,L))return false;
    double sum=0,mx=0,my=0,bx=0,by=0;
    for(int k=st.off[i];k<st.off[i+1];++k){
        int j=st.idx[k];
        double B[5],w=st.observation(i,j,st.expanded,false,B);
        if(w<=0)continue;
        L[k]=w;
        if(j<st.q.fluid){
            sum+=w*(B[2]+B[4]);mx+=w*B[0];my+=w*B[1];
        }else{
            auto wall=st.wall[j-st.q.fluid];
            bx+=w*wall.nx*wall.nx;by+=w*wall.ny*wall.ny;
        }
    }
    if(sum<1.e-10)return false;
    for(int k=st.off[i];k<st.off[i+1];++k){
        int j=st.idx[k];
        L[k]*=4/sum;
        if(j>=st.q.fluid){
            auto wall=st.wall[j-st.q.fluid];
            L[k]*=-((bx>0?mx*wall.nx/bx:0)+(by>0?my*wall.ny/by:0));
        }
    }
    return true;
}
struct Quality {double bias,ratio,diagonal;};
LS_HD inline Quality quality(Stencil st,int i,double rad,const double* wx,const double* wy,const double* L){
    double a=0,b=0,c=0,norm=0;
    for(int k=st.off[i];k<st.off[i+1];++k){
        int j=st.idx[k];
        if(j>=st.q.fluid && st.wall[j-st.q.fluid].kind!=2)continue;
        a+=wx[k]; b+=wy[k]; c+=L[k]; norm+=fabs(L[k]);
    }
    return {rad*sqrt(a*a+b*b),norm>0?c/norm:0,c};
}
inline Cells bounds(const Vec& x,const Vec& y,const std::vector<Wall>& walls,double size){
    double lx=x.front(),hx=lx,ly=y.front(),hy=ly;
    auto add=[&](double a,double b){
        lx=std::min(lx,a);hx=std::max(hx,a);ly=std::min(ly,b);hy=std::max(hy,b);
    };
    for(size_t i=0;i<x.size();++i)add(x[i],y[i]);
    for(auto w:walls)add(w.x,w.y);
    double nx=(hx-lx)/size+6,ny=(hy-ly)/size+6;
    if(!(nx*ny<2147483647))throw Error(4,"invalid bounding box");
    return {lx-2*size,ly-2*size,size,int(nx),int(ny)};
}
// Fluid velocity Taylor coefficients with no-slip values, or normal velocity
// and homogeneous tangential derivative for an axis-aligned slip wall.
LS_HD inline bool velocity_fit(Stencil st,int i,double rad,const double* u,const double* v,
                               Settings z,int comp,double* a){
    Fit<5> m{};
    for(int l=0;l<5;++l)a[l]=0;
    const auto q=st.q;
    double center=comp?v[i]:u[i];
    for(int k=st.off[i];k<st.off[i+1];++k){
        int j=st.idx[k];
        bool flux=false;
        double value;
        if(j<q.fluid)value=(comp?v[j]:u[j])-center;
        else{
            Wall w=st.wall[j-q.fluid];
            if(w.kind==2){
                // Fully developed outlet, zero streamwise derivative.
                flux=true;value=0;
            }else if(w.kind==1){
                double s=w.y/z.height;
                value=(comp?0:6*z.inlet*s*(1-s)+z.modeNow*sin(3.141592653589793*s))-center;
            }else{
                flux=z.slip && (comp?w.ny:w.nx)==0;
                value=flux?0:-center;
            }
        }
        double B[5],weight=st.observation(i,j,rad,flux,B);
        if(weight<=0)continue;
        if(j>=q.fluid && st.wall[j-q.fluid].kind==2){
            B[0]=1;B[1]=0;B[2]=2*(q.x[j]-q.x[i])/st.h;B[3]=(q.y[j]-q.y[i])/st.h;B[4]=0;
        }
        m.add(B,weight);
        for(int l=0;l<5;++l)a[l]+=weight*B[l]*value;
    }
    if(!m.factor())return false;
    m.solve(a);return true;
}
// All temporary device arrays are owned by this geometry, not by the case.
struct Geometry {
    D x,y;
    Buffer<Wall> wall;
    Buffer<Segment> faces;
    I wet;
    Points points;
    Adjacency adj;
    Stencil stencil;
    Geometry(const Case& c,const Vec& X,const Vec& Y):
        x(X.size()+c.cloud.walls.size()),y(x.n),wall(c.cloud.walls),faces(c.cloud.segments),
        wet(wall.n),points{int(X.size()),int(x.n),x.p,y.p,faces.p,int(faces.n)},
        adj(prepare(c,X,Y)),stencil{points,wall.p,adj.offset.p,adj.index.p,c.h,c.support,c.expanded,1e300,wet.p}{
        wet_samples(stencil,wet.p);
    }
    Adjacency prepare(const Case& c,const Vec& X,const Vec& Y){
        D a(X),b(Y);
        auto px=x.p,py=y.p,ax=a.p,ay=b.p;
        auto w=wall.p;
        int n=points.fluid;
        each(points.total,LS_FOR(int i){
            px[i]=i<n?ax[i]:w[i-n].x;py[i]=i<n?ay[i]:w[i-n].y;
        });
        return neighbors(points,bounds(X,Y,c.cloud.walls,c.h*c.expanded));
    }
};
inline void add_viscosity(const Case& c,double* u,double* v){
    auto z=c.cfg;
    if(!z.nu)return;
    Geometry g(c,c.cloud.x,c.cloud.y);
    auto st=g.stencil;
    I spray(z.splash?st.q.fluid:0);
    if(z.splash){
        classify_splash(st,spray.p);
        st.splash=spray.p;
        wet_samples(st,g.wet.p);
    }
    D du(st.q.fluid),dv(st.q.fluid);
    auto a=du.p,b=dv.p;
    double factor=2*c.dt*z.nu/(c.h*c.h);
    each(st.q.fluid,LS_FOR(int i){
        if(st.detached(i)){a[i]=b[i]=0;return;}
        double coef[5];
        for(int d=0;d<2;++d){
            bool ok=velocity_fit(st,i,st.base,u,v,z,d,coef)||velocity_fit(st,i,st.expanded,u,v,z,d,coef);
            (d?b:a)[i]=ok?factor*(coef[2]+coef[4]):0;
        }
    });
    each(st.q.fluid,LS_FOR(int i){u[i]+=a[i];v[i]+=b[i];});
}
}

namespace ls {
// Work in the relative frame of a stationary tank. Only the finite projections
// of the currently supported axis-aligned segments can constrain a trajectory.
LS_HD inline bool constrain(Points q,double h,double x0,double y0,double& x,double& y){
    bool contact=false;
    double guard=.05*h;
    for(int k=0;k<q.faces;++k){
        auto s=q.segments[k];
        bool vertical=s.ax==s.bx;
        double side=vertical?s.ax:s.ay,sign=side==0?1:-1;
        double before=sign*((vertical?x0:y0)-side),after=sign*((vertical?x:y)-side);
        if(after>=guard||after>=before)continue;
        double frac=fmax(0.,(before-guard)/(before-after));
        double t=vertical?y0+frac*(y-y0):x0+frac*(x-x0);
        double a=vertical?s.ay:s.ax,b=vertical?s.by:s.bx;
        if(t<fmin(a,b)-1.e-12*h||t>fmax(a,b)+1.e-12*h)continue;
        if(vertical)x=side+sign*guard;
        else y=side+sign*guard;
        contact=true;
    }
    return contact;
}
LS_HD inline double clearance(Settings z,double x,double y){
    if(z.channel)return fmin(y,z.height-y);
    if(z.openTank)return y>z.height?y:fmin(y,fmin(x,z.width-x));
    return 1.e300;
}
LS_HD inline double norm_weight(double r,double radius){
    double t=fmax(1-r/radius,0.);return t*t;
}
// Least-squares velocity regularization. Preserve quadratic fields in a
// well-supported cloud. The center sample is included with unit weight.
inline void regularize(Stencil st,double* u,double* v,Settings z){
    if(!z.filter)return;
    int n=st.q.fluid;
    D du(n),dv(n);auto a=du.p,b=dv.p;
    each(n,LS_FOR(int i){
        auto q=st.q;
        Fit<6> m{};
        double c[6]{},d[6]{},center[6]={1};
        m.add(center,1.);
        double sx=0,sy=0,total=0;
        for(int k=st.off[i];k<st.off[i+1];++k){
            int j=st.idx[k];if(j>=n)continue;
            double x=(q.x[j]-q.x[i])/st.h,y=(q.y[j]-q.y[i])/st.h;
            double dist=hypot(x,y);
            if(dist>=st.base)continue;
            double B[6]={1,x,y,x*x,x*y,y*y};
            double w=norm_weight(dist,st.base);
            m.add(B,w);
            for(int l=0;l<6;++l){c[l]+=w*B[l]*(u[j]-u[i]);d[l]+=w*B[l]*(v[j]-v[i]);}
            sx+=w*(u[j]-u[i]);sy+=w*(v[j]-v[i]);total+=w;
        }
        bool ok=m.factor();
        if(ok){m.solve(c);m.solve(d);}
        double blend=z.rough?.35:0.;
        a[i]=z.filter*((ok?(1-blend)*c[0]:0)+(ok?blend:1)*sx/(1+total));
        b[i]=z.filter*((ok?(1-blend)*d[0]:0)+(ok?blend:1)*sy/(1+total));
    });
    each(n,LS_FOR(int i){u[i]+=a[i];v[i]+=b[i];});
}

// Rebuild ARC on the post-advection snapshot before computing displacements.
void redistribute(const Case& c,Result& r,LinearSolver* solver){
    Settings z=c.cfg;
    if(!z.shift||!z.lambda)return;
    double fraction=z.shiftTime>0?std::min(1.,c.dt/z.shiftTime):1.;
    r.shiftScale=fraction;
    double h=c.h,dt=c.dt;
    Geometry g(c,r.x,r.y);
    auto st=g.stencil;
    auto q=st.q;
    int n=q.fluid;
    Directions dir=directions();
    I surf(n);D nx(n),ny(n);
    auto fs=surf.p;auto ex=nx.p,ey=ny.p;
    I splash(r.splash);st.splash=z.splash?splash.p:nullptr;
    auto tagged=Buffer<int>(r.surface);auto was=tagged.p;
    each(n,LS_FOR(int i){
        if(st.detached(i)){fs[i]=1;ex[i]=ey[i]=0;return;}
        if(z.detector!=Detector::Arc){
            auto tag=scan_surface(st,i,z,dir);
            fs[i]=tag.surface;ex[i]=tag.nx;ey[i]=tag.ny;
            return;
        }
        unsigned bits=z.channel?0:exposure(st,i,z.strong,dir);
        if(!z.channel&&was[i]&&!starts(bits,z.run))bits=exposure(st,i,z.weak,dir);
        bits=confirm_arc(st,i,bits,z,dir);
        fs[i]=starts(bits,z.confirm?2:z.run)!=0;
        double sx=0,sy=0;int gaps=0;
        for(int a=0;a<32;++a)if(bits&(1u<<a)){
            sx+=dir.x[a];sy+=dir.y[a];
            if(!(bits&(1u<<((a+1)%32))))++gaps;
        }
        double d=hypot(sx,sy);
        ex[i]=ey[i]=0;
        if(gaps==1 && d>1.e-8){ex[i]=sx/d;ey[i]=sy/d;}
    });
    double n0=0;
    for(int i=-8;i<=8;++i)for(int j=-8;j<=8;++j)
        if(i||j)n0+=norm_weight(std::hypot(i,j),st.base);
    D volX(z.volumeShift?n:0),volY(z.volumeShift?n:0);
    auto vx=volX.p,vy=volY.p;
    if(z.volumeShift){
        double speed=0;
        for(int i=0;i<n;++i)if(!r.splash[i])speed=std::max(speed,std::hypot(r.u[i],r.v[i]));
        r.volumeSolve=volume_gradient(st,fs,z.volumeShift*speed*dt/h,vx,vy,solver);
    }
    Buffer<ShiftObservation> observations(z.shiftAudit?n:0);
    auto audit=observations.p;
    Buffer<Release> proposals(z.tensor&&z.tensorGain>0?n:0);
    auto sites=proposals.p;
    if(sites)each(n,LS_FOR(int i){
        sites[i]=fs[i]||st.detached(i)?Release{}:wall_release(st,i,z);
    });
    I selectedSites(sites?n:0);auto chosen=selectedSites.p;
    I owners(z.protectWall?q.total-n:0),blocked(z.protectWall?n:0);
    auto witness=owners.p,stop=blocked.p;
    if(witness)wall_witnesses(st,witness);
    D dx(n),dy(n),du(n),dv(n),oldU(r.u),oldV(r.v);
    auto sx=dx.p,sy=dy.p,au=du.p,av=dv.p,u=oldU.p,v=oldV.p;
    each(n,LS_FOR(int i){
        sx[i]=sy[i]=au[i]=av[i]=0;
        if(audit)audit[i]=ShiftObservation{};
        if(chosen)chosen[i]=0;
        if(stop)stop[i]=0;
        double x=q.x[i],y=q.y[i];
        if(z.channel && (x<st.base*h||z.width-x<st.base*h))return;
        if(fs[i]&&(z.freezeSurface||(ex[i]==0&&ey[i]==0)))return;
        double cutoff=st.base;
        if(!fs[i])for(int k=st.off[i];k<st.off[i+1];++k){
            int j=st.idx[k];
            if(j<n && !st.detached(j) && fs[j])cutoff=fmin(cutoff,hypot(x-q.x[j],y-q.y[j])/h+.1);
        }
        double ax=0,ay=0;
        for(int k=st.off[i];k<st.off[i+1];++k){
            int j=st.idx[k];if(j>=n||st.detached(j))continue;
            double rx=(x-q.x[j])/h,ry=(y-q.y[j])/h,dist=hypot(rx,ry);
            if(dist>cutoff||dist<1.e-10)continue;
            double t=norm_weight(dist,st.base)/(dist*dist);
            ax+=rx*t;ay+=ry*t;
        }
        ax*=z.lambda*2*h/n0;ay*=z.lambda*2*h/n0;
        if(z.regular){
            for(int k=st.off[i];k<st.off[i+1];++k){
                int j=st.idx[k];if(j>=n||st.detached(j))continue;
                double rx=x-q.x[j],ry=y-q.y[j],dist=hypot(rx,ry);
                if(dist>=.98*h||dist<1.e-10*h)continue;
                double factor=z.repulsion*(.98*h-dist)/dist;
                ax+=factor*rx;ay+=factor*ry;
            }
        }
        PairDemand demand{};
        if(z.predictShift||z.slideShift||z.adaptiveCap){
            for(int k=st.off[i];k<st.off[i+1];++k){
                int j=st.idx[k];if(j>=n||st.detached(j))continue;
                demand.add(x-q.x[j],y-q.y[j],u[i]-u[j],v[i]-v[j],h,dt,fraction);
            }
            if(z.predictShift){
                ax+=demand.x/fraction;ay+=demand.y/fraction;
                if(audit)audit[i].radial=hypot(demand.x,demand.y)>1.e-10*h;
            }
        }
        if(vx){
            ax+=vx[i]/fraction;ay+=vy[i]/fraction;
            if(audit)audit[i].volume=hypot(vx[i],vy[i])>1.e-10*h;
        }
        bool active=selected(st,i,sites);
        if(active){
            ax+=h*z.tensorGain*sites[i].x;
            ay+=h*z.tensorGain*sites[i].y;
        }
        if(fs[i]){
            double dn=ax*ex[i]+ay*ey[i];
            ax-=dn*ex[i];ay-=dn*ey[i];
        }
        bool wx=z.openTank&&y<=z.height&&fmin(x,z.width-x)<h;
        bool wy=(z.openTank||z.channel)&&(y<h||(z.channel&&z.height-y<h));
        if(fs[i]&&(wx||wy))return;
        if(!z.clearanceShift)project_wall_shift(ax,ay,x,y,wx,wy,z);
        // Predictive and potential proposals already include dt. The division
        // above avoids a second time scaling in the shared limiter.
        double limit=demand.limit(h,fraction,z.cap,z.adaptiveCap);
        double cap=z.adaptiveCap?limit/fraction:z.cap*h;
        if(audit)audit[i].raised=limit>z.cap*h*fraction+1.e-12*h;
        double f=cap/fmax(cap,hypot(ax,ay));
        ax*=f;ay*=f;
        if(z.shiftTime>0){ax*=fraction;ay*=fraction;}
        if(z.slideShift && add_slide(st,i,demand,dt,limit,fs[i],ex[i],ey[i],wx,wy,z,ax,ay)){
            if(audit)audit[i].slide=1;
        }
        if(z.clearanceShift)project_clearance(st,i,ax,ay);
        if(clearance(z,x+ax,y+ay)<.05*h)return;
        if(witness&&!retains_coverage(st,i,witness,ax,ay)){stop[i]=1;return;}
        double a[5],b[5];
        if(!velocity_fit(st,i,st.base,u,v,z,0,a)||!velocity_fit(st,i,st.base,u,v,z,1,b))return;
        if(active)chosen[i]=1;
        sx[i]=ax;sy[i]=ay;
        au[i]=(a[0]*ax+a[1]*ay)/h;
        av[i]=(b[0]*ax+b[1]*ay)/h;
    });
    // Reject any candidate closing an already tight pair. Test the global
    // choice with both displacements and with just one side moving.
    D X(n),Y(n),U(n),V(n);
    auto xx=X.p,yy=Y.p,uu=U.p,vv=V.p;
    each(n,LS_FOR(int i){
        bool allow=true;
        for(int k=st.off[i];k<st.off[i+1];++k){
            int j=st.idx[k];if(j>=n)continue;
            double x=q.x[i]-q.x[j],y=q.y[i]-q.y[j];
            double d=fmin(.55*h,hypot(x,y));
            if(hypot(x+sx[i],y+sy[i])<d || hypot(x+sx[i]-sx[j],y+sy[i]-sy[j])<d)allow=false;
        }
        if(chosen&&!allow)chosen[i]=0;
        xx[i]=q.x[i]+(allow?sx[i]:0);yy[i]=q.y[i]+(allow?sy[i]:0);
        uu[i]=u[i]+(allow?au[i]:0);vv[i]=v[i]+(allow?av[i]:0);
    });
    if(z.remap!=Remap::Taylor){
        D area(c.cloud.area);
        if(!remap_velocity({n,q.x,q.y,u,v,area.p,xx,yy,uu,vv},z.remap,c.gx,c.gy)){
            r.shiftRejected=true;
            if(z.shiftAudit){
                r.beforeX=r.x;r.beforeY=r.y;r.beforeU=r.u;r.beforeV=r.v;
            }
            return;
        }
    }
    if(audit){
        each(n,LS_FOR(int i){
            if(st.detached(i))return;
            for(int k=st.off[i];k<st.off[i+1];++k){
                int j=st.idx[k];if(j<=i||j>=n||st.detached(j))continue;
                double a=hypot(xx[i]-xx[j],yy[i]-yy[j])/h;
                audit[i].minAfter=fmin(audit[i].minAfter,a);
                audit[i].close+=a<.65;
                audit[i].veryClose+=a<.5;
            }
        });
        double minimum=1.e300;
        for(auto a:observations.host()){
            r.radialSites+=a.radial;r.raisedSites+=a.raised;r.slideSites+=a.slide;r.volumeSites+=a.volume;
            r.closePairs+=a.close;r.tightPairs+=a.veryClose;minimum=std::min(minimum,a.minAfter);
        }
        r.minAfter=minimum<1.e300?minimum:0.;
    }
    auto newX=X.host(),newY=Y.host(),newU=U.host(),newV=V.host();
    if(chosen)for(int site:selectedSites.host())r.tensorSites+=site;
    if(stop)for(int v:blocked.host())r.coverageStops+=v;
    double mx=0,my=0;
    for(int i=0;i<n;++i){
        double x=r.x[i],y=r.y[i];
        if((z.openTank&&y<=z.height&&((x<h&&newX[i]>x)||(z.width-x<h&&newX[i]<x)))||
           ((z.openTank||z.channel)&&y<h&&newY[i]>y)||
           (z.channel&&z.height-y<h&&newY[i]<y))++r.wallDepartures;
        double mass=c.rho*c.cloud.area[i];
        r.shiftPath+=std::hypot(newX[i]-x,newY[i]-y)/n;
        r.shiftPotential-=mass*(c.gx*(newX[i]-x)+c.gy*(newY[i]-y));
        r.shiftL+=mass*(newX[i]*newV[i]-newY[i]*newU[i]-x*r.v[i]+y*r.u[i]);
        r.shiftMax=std::max(r.shiftMax,std::hypot(newX[i]-r.x[i],newY[i]-r.y[i]));
        mx+=mass*(newU[i]-r.u[i]);my+=mass*(newV[i]-r.v[i]);
        r.shiftEnergy+=.5*mass*(newU[i]*newU[i]+newV[i]*newV[i]-r.u[i]*r.u[i]-r.v[i]*r.v[i]);
    }
    r.shiftPx=mx;r.shiftPy=my;
    r.shiftMomentum=std::hypot(mx,my);
    r.x.swap(newX);r.y.swap(newY);r.u.swap(newU);r.v.swap(newV);
    if(z.shiftAudit){
        r.beforeX.swap(newX);r.beforeY.swap(newY);r.beforeU.swap(newU);r.beforeV.swap(newV);
    }
}
}
