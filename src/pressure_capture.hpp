#pragma once
// Opt-in post-acceptance archive, only for the fixed-ID dam study.
// Layout: magic (8 bytes), n,nwall (u64), then one fixed-size record
// per accepted step, with no structure padding. Read with pressure_events.py.
namespace ls {
struct PressureCapture {
    std::ofstream out;
    double start;
    std::size_t n,nw;
    template<class T> void put(const T& v){
        out.write(reinterpret_cast<const char*>(&v),sizeof(v));
    }
    template<class T> void array(const std::vector<T>& v,size_t size){
        if(v.size()!=size)throw Error(7,"invalid pressure capture length");
        out.write(reinterpret_cast<const char*>(v.data()),size*sizeof(T));
    }
    PressureCapture(const fs::path& path,const Case& c,double start):
        start(start),n(c.cloud.x.size()),nw(c.cloud.walls.size()){
        if(!start)return;
        static_assert(sizeof(double)==8&&sizeof(int)==4);
        const std::uint32_t order=1;
        if(*reinterpret_cast<const unsigned char*>(&order)!=1)throw Error(7,"capture requires little endian");
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out.open(path/"pressure_steps.bin",std::ios::binary);
        out.write("LSMPSP01",8);
        put(std::uint64_t(n));put(std::uint64_t(nw));
    }
    void record(int step,double time,double dt,const Result& r){
        if(!start||time<start)return;
        put(std::uint64_t(step));put(time);put(dt);
        for(auto a:{&r.xp,&r.yp,&r.up,&r.vp,&r.pressure,&r.div,&r.divPressure,&r.divRepair,&r.divAfter,
                    &r.deltaX,&r.deltaY,&r.beforeU,&r.beforeV,&r.x,&r.y,&r.u,&r.v})array(*a,n);
        for(auto a:{&r.surface,&r.splash,&r.order,&r.guard})array(*a,n);
        array(r.normalFlux,nw);
    }
};
}
