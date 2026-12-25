"""Initialize all six fixed-cloud tests with the same accepted dam frame."""
import argparse
from io import StringIO
from pathlib import Path
import subprocess

import numpy as np
from cloud_quality import data
from tensor_study import VARIANTS, frame, save
from wall_shift import read_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--exe",type=Path,default=Path("build/mac/frozen_shift"))
    parser.add_argument("--iterations",type=int,default=120)
    parser.add_argument("--gain",type=float,default=.02)
    args=parser.parse_args()
    case_dir=Path(__file__).resolve().parents[1]/'cases'
    root=args.snapshot.parent.parent
    cfg=read_json(root,"config.json")
    h=cfg["dp_m"]
    assert cfg["case"]=="dam_break" and cfg["geometry"]==read_json(case_dir,'dam_break.json')['geometry']
    nx=round(cfg['geometry']['column_width_m']/h)
    w=np.genfromtxt(root/"walls.csv",names=True,delimiter=",")
    mask=(w["nx"]==-1)&(w["y"]<.15)
    wall=np.c_[w['x'][mask],w['y'][mask]]/h
    x,f=data(args.snapshot)
    text=StringIO()
    np.savetxt(text,np.c_[f['id'],x,f['surface'],f['splash_size']],fmt='%d %.17g %.17g %d %d')
    args.output.mkdir(exist_ok=True,parents=True)
    results=[]
    for tag,(mode,constraint) in VARIANTS.items():
        run=subprocess.run([str(args.exe.resolve()),str(case_dir),str(h),mode,constraint,
                            str(args.gain),str(args.iterations)],text=True,input=text.getvalue(),
                           check=True,stdout=subprocess.PIPE)
        frames=np.loadtxt(StringIO(run.stdout)).reshape(-1,len(x),3)
        np.testing.assert_array_equal(frames[0,:,1:],x)
        for block in frames:
            it=int(block[0,0])
            assert np.all(block[:,0]==it)
            xy=block[:,1:]/h
            results.append(dict(tag=tag,iteration=it,**frame(xy,f['id'],wall,nx)))
        np.save(args.output/(tag+'.npy'),frames[-1,:,1:]/h)
        row=results[-1]
        print(tag,*(round(row[k],5) for k in ('n_strip','nn','close','band_rms','wall_max','dry')),flush=True)
    save(args.output/'relaxation.csv',results)


if __name__=="__main__":
    main()
