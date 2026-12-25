"""Audit accepted steps, including partial dam trajectories; no solver dependencies."""
import argparse
import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from cloud_quality import data
from impact_metrics import probe_details, volume


def core_divergence(x, velocity, h):
    """Independent linear LS estimate on accepted positions, ignoring solver tags."""
    i, j = cKDTree(x).query_pairs(2.1*h, output_type="ndarray").T
    i, j = np.r_[i,j], np.r_[j,i]
    dx, dy = ((x[j]-x[i])/h).T
    du, dv = (velocity[j]-velocity[i]).T
    w = (1-np.hypot(dx,dy)/2.1)**2

    def moment(v):
        return np.bincount(i, weights=w*v, minlength=len(x))

    xx, xy, yy = moment(dx*dx), moment(dx*dy), moment(dy*dy)
    det = xx*yy-xy*xy
    # Keep the angularly supported fluid interior, including any ARC mistakes.
    count = np.bincount(i, minlength=len(x))
    use = ((count>=8) & (det>.1*(xx+yy)**2)
           & (np.hypot(moment(dx),moment(dy))<.2*moment(1)))
    value = yy*moment(dx*du)+xx*moment(dy*dv)-xy*(moment(dy*du)+moment(dx*dv))
    return value[use]/(h*det[use])


def audit(folder):
    read = lambda f: json.loads((folder/f).read_text())
    cfg = read("config.json")
    opt = read("stabilization.json")
    assert cfg["case"]=="dam_break"
    assert opt["filter"]==opt["pair_viscosity"]==opt["volume_gain"]==opt["reentry"]==0
    s = np.genfromtxt(folder/"steps.csv", names=True, delimiter=",", ndmin=1)
    assert len(s)>0 and np.array_equal(s["step"],np.arange(1,len(s)+1))
    assert np.isfinite(s.view(float)).all() and (s["true_residual"]<=s["tolerance"]).all()
    assert (s["n_after"]==s["n_before"][0]).all()
    h, t = cfg["dp_m"], s["t"][-1]
    end = "completed" if (folder/"summary.json").exists() else read("failure.json")["message"]
    if end=="completed" and abs(t-cfg["end_s"])>1.e-10:
        end = "step limit"
    out = dict(path=str(folder.parent), backend=read("environment.json")["backend"],
               h=h, dt_max=cfg["dt_max_s"], target=cfg["end_s"], steps=len(s), t=t, status=end)
    for key in ("projection","splash_enabled","rank_repair","coupled_gradient","type_b","ddc","surface_smooth"):
        out[key] = opt.get(key,False)
    if "splash_count" in s.dtype.names:
        np.testing.assert_array_equal(np.cumsum(s["splash_enter"]-s["splash_leave"]),s["splash_count"])
        out["max_splash"] = int(s["splash_count"].max())
        for key in ("splash_enter","splash_leave","rank_pressure","rank_velocity","ridge_count",
                    "type_b_rows","coupled_rows","ddc_rows","smooth_rows","smooth_skipped"):
            if key in s.dtype.names:
                out[key] = int(s[key].sum())
    # Windows are valid even for early stops only if the whole window exists.
    if t>=.60:
        probes = probe_details(folder)
        for key in ("peak1_Pa","peak1_s","J88_Pa_s","coverage88","supported_s"):
            if key in probes:
                out[key] = probes[key]
        w = np.clip(.60-s["t"]+s["dt"],0,s["dt"])
        out["solver_div60"] = np.sqrt(np.average(s["div_after_rms"]**2,weights=w))
        out["impulse60"] = np.sum(s["impulse_Ns_m"]*w/s["dt"])
        if (folder/"particles.pvd").exists():
            items = ET.parse(folder/"particles.pvd").findall("Collection/DataSet")
            x0,_ = data(folder/items[0].get("file"))
            area0 = np.array(volume(x0,h,1.5))
            records = []
            for target in np.arange(1,25)*.025:
                frame = min(items,key=lambda d:abs(float(d.get("timestep"))-target))
                time = float(frame.get("timestep"))
                if abs(time-target)>cfg["dt_max_s"]+1.e-9:
                    continue
                x, a = data(folder/frame.get("file"))
                assert len(x)==len(x0) and np.allclose(a["area"],h*h,rtol=1.e-12,atol=0)
                if "splash_size" in a:
                    assert np.all((a["splash_size"]>=0)&(a["splash_size"]<=4))
                    assert np.all(a["surface"][a["splash_size"]>0]==1)
                div = core_divergence(x,np.c_[a["u"],a["v"]],h)
                if len(div):
                    records.append((np.mean(div**2),len(div)/len(x)))
                if abs(target-.60)<1.e-9:
                    out["area_time"] = time
                    out["center_pct"],out["offset_pct"] = 100*(np.array(volume(x,h,1.5))/area0-1)
            if len(records)==24:
                out["core_div60"] = np.sqrt(np.mean(np.array(records)[:,0]))
                out["core_fraction"] = np.mean(np.array(records)[:,1])
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("directories",nargs="+",type=Path)
    args = parser.parse_args()
    table = [audit(d) for d in args.directories]
    with args.output.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in table for k in row)))
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        print(row["path"],*(round(row.get(k,float("nan")),4) for k in
            ("t","peak1_Pa","J88_Pa_s","coverage88","solver_div60","core_div60","core_fraction","center_pct","offset_pct","impulse60")))
