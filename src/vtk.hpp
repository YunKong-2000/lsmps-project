#pragma once
// XML PolyData output. State and pressure live on different time-step
// geometries. Never associate pressure by array slot after port compaction.
#include <sstream>
namespace ls {
template<class PointArrays>
void point_file(const fs::path& path,const Vec& x,const Vec& y,const char* active,PointArrays arrays){
    save(path,[&](auto& o){
        const auto n=x.size();
        if(y.size()!=n)throw Error(7,"inconsistent VTK point coordinates");
        o<<"<?xml version=\"1.0\"?>\n<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\"><PolyData>\n"
         <<"<Piece NumberOfPoints=\""<<n<<"\" NumberOfVerts=\""<<n<<"\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">\n"
         <<"<PointData "<<active<<">\n";
        auto array=[&](const char* type,const char* name,const auto& values){
            if(values.size()!=n)throw Error(7,std::string("length mismatch: ")+name);
            o<<"<DataArray type=\""<<type<<"\" Name=\""<<name<<"\" format=\"ascii\">\n";
            for(auto value:values)o<<value<<" ";
            o<<"\n</DataArray>\n";
        };
        arrays(array,o);
        o<<"</PointData><Points><DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";
        for(size_t i=0;i<n;++i)o<<x[i]<<" "<<y[i]<<" 0\n";
        o<<"</DataArray></Points><Verts>\n";
        std::vector<std::uint64_t> offsets(n);
        for(size_t i=0;i<n;++i)offsets[i]=i;
        array("UInt64","connectivity",offsets);
        for(auto& i:offsets)++i;
        array("UInt64","offsets",offsets);
        o<<"</Verts></Piece></PolyData></VTKFile>\n";
    });
}
void write_vtp(const fs::path& path,const Case& c,const Result* r,const Result* prior=nullptr){
    const auto& f=c.cloud;
    point_file(path,r?r->x:f.x,r?r->y:f.y,"Scalars=\"speed\" Vectors=\"velocity\"",[&](auto array,auto& o){
        const Vec& u=r?r->u:f.u;
        const Vec& v=r?r->v:f.v;
        array("UInt64","id",f.id);array("Int32","surface",f.surface);
        array("Int32","splash_size",f.splash.empty()?Ind(f.x.size(),0):f.splash);
        array("Float64","area",f.area);array("Float64","u",u);array("Float64","v",v);
        if(prior&&!prior->beforeX.empty()){
            array("Float64","pre_shift_x",prior->beforeX);array("Float64","pre_shift_y",prior->beforeY);
            array("Float64","pre_shift_u",prior->beforeU);array("Float64","pre_shift_v",prior->beforeV);
        }
        Vec speed(u.size());
        o<<"<DataArray type=\"Float64\" Name=\"velocity\" NumberOfComponents=\"3\" format=\"ascii\">\n";
        for(size_t i=0;i<u.size();++i){
            o<<u[i]<<" "<<v[i]<<" 0\n";
            speed[i]=std::hypot(u[i],v[i]);
        }
        o<<"</DataArray>\n";
        array("Float64","speed",speed);
    });
}
void write_pressure(const fs::path& path,const std::vector<std::uint64_t>& ids,const Result& r){
    point_file(path,r.xp,r.yp,"Scalars=\"p_pa\"",[&](auto array,auto&){
        array("UInt64","id",ids);array("Float64","p_pa",r.pressure);
        array("Int32","surface",r.surface);array("Int32","risk",r.risk);
        array("Int32","stencil_mode",r.order);array("Int32","predictor_clipped",r.guard);
        array("Int32","splash_size",r.splash);array("Int32","fit_status",r.fitStatus);
        array("Int32","operator_mask",r.operators);
        array("Float64","local_du",r.localDU);array("Float64","local_dv",r.localDV);
        if(!r.smoothDU.empty()){
            array("Float64","smooth_du",r.smoothDU);array("Float64","smooth_dv",r.smoothDV);
        }
        array("Float64","ddc_scale",r.ddcScale);
        array("Int32","arc_candidate",r.provisional);
        if(!r.litBins.empty())array("UInt32","lit_bins",r.litBins);
        array("UInt32","arc_mask",r.arcs);array("Float64","bias",r.bias);
        array("Float64","lap_ratio",r.ratio);array("Float64","div_pressure",r.divPressure);
        array("Float64","div_repair",r.divRepair);
        array("Float64","repair_du",r.deltaX);array("Float64","repair_dv",r.deltaY);array("Float64","div_before",r.div);
        if(!r.ppeDiv.empty())array("Float64","div_ppe",r.ppeDiv);
        array("Float64","div_corrected",r.divAfter);
    });
}
void write_walls(const fs::path& path,const Cloud& cloud){
    if(cloud.walls.empty())return;
    save(path,[&](auto& o){
        const auto n=cloud.walls.size();
        o<<"<?xml version=\"1.0\"?>\n<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\"><PolyData>\n"
         <<"<Piece NumberOfPoints=\""<<2*n<<"\" NumberOfVerts=\"0\" NumberOfLines=\""<<n<<"\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">\n"
         <<"<CellData><DataArray type=\"Int32\" Name=\"kind\" format=\"ascii\">\n";
        for(auto w:cloud.walls)o<<w.kind<<" ";
        o<<"</DataArray><DataArray type=\"Int32\" Name=\"face\" format=\"ascii\">\n";
        for(auto w:cloud.walls)o<<w.face<<" ";
        o<<"</DataArray></CellData><Points><DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";
        for(auto w:cloud.walls)for(double s:{-.5,.5})
            o<<w.x-s*w.ny*w.length<<" "<<w.y+s*w.nx*w.length<<" 0\n";
        o<<"</DataArray></Points><Lines><DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">\n";
        for(size_t i=0;i<2*n;++i)o<<i<<" ";
        o<<"</DataArray><DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n";
        for(size_t i=1;i<=n;++i)o<<2*i<<" ";
        o<<"</DataArray></Lines></Piece></PolyData></VTKFile>\n";
    });
}
struct Collection {
    fs::path path;
    std::vector<std::pair<double,std::string>> frames;
    void append(double t,const std::string& relative){
        if(!frames.empty()&&frames.back().first>=t)throw Error(7,"non-increasing PVD time");
        frames.emplace_back(t,relative);
        // Publish the index only after the frame itself has been renamed.
        save(path,[&](auto& o){
            o<<"<?xml version=\"1.0\"?>\n<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n  <Collection>\n";
            for(const auto& frame:frames)
                o<<"    <DataSet timestep=\""<<frame.first<<"\" group=\"\" part=\"0\" file=\""<<frame.second<<"\"/>\n";
            o<<"  </Collection>\n</VTKFile>\n";
        });
    }
};
}
