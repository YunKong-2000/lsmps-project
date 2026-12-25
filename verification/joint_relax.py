"""CPU-only sensitivity experiment. Build an isolated copy, leaving production sources unchanged."""
from pathlib import Path
import argparse,os,shutil,subprocess
from concurrent.futures import ThreadPoolExecutor

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--jobs',type=int,default=3)
    args=parser.parse_args()
    folder=Path('build/joint_relax')
    scratch=folder/'src'
    shutil.copytree('src',scratch,dirs_exist_ok=True)
    path=scratch/'engine.hpp'
    code=path.read_text()
    pattern='''            source=-rho*h/dt*rowSource.net;
            used[i]=(rowSource.net+dt/(rho*h)*wallSum)/h;'''
    assert code.count(pattern)==1
    code=code.replace(pattern,'''            const double independent=source+wallSum;
            source=(1.-mix)*independent-mix*rho*h/dt*rowSource.net;
            used[i]=(wallSum-source)*dt/(rho*h*h);''')
    path.write_text('#include <cstdlib>\n'+code.replace('    const bool joint=z.wallDiv',
            '    static const double mix=std::atof(std::getenv("PAIR_FRACTION"));\n    const bool joint=z.wallDiv'))
    exe=folder/'run'
    subprocess.run(['c++','-std=c++17','-O3','-DNDEBUG',str(scratch/'reference.cpp'),
                    'build/mac/liblsmps_host.a','-o',str(exe)],check=True)
    def run(case):
        batch,problem,dp,dt,end,mix=case
        root=args.out/batch/str(mix)
        subprocess.run(['bash','verification/joint_runs.sh',exe,root,problem,dp,dt,end,'wet_affine'],
                     env=dict(os.environ,PAIR_FRACTION=str(mix)),check=True)
        (root/'fraction.txt').write_text(str(mix)+'\n')
    jobs=[(batch,problem,dp,dt,end,mix)
          for batch,problem,dp,dt,end in [('long','hydrostatic','.03125','.005','20'),
          ('coarse','dam_break','.0125','.0005','.63'),('half','dam_break','.0125','.00025','.63')]
          for mix in (.25,.5,.75)]
    with ThreadPoolExecutor(args.jobs) as pool:list(pool.map(run,jobs))
if __name__=='__main__':main()
