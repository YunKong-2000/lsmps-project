"""Run with ParaView pvpython. Load, check and optionally style one simulation."""
import argparse
import csv
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET
from paraview import simple as pv


def read(root, name, scalar):
    index = root/(name+'.pvd')
    datasets = ET.parse(index).findall('Collection/DataSet')
    expected = [float(d.attrib['timestep']) for d in datasets]
    assert expected and all(t < u for t, u in zip(expected, expected[1:]))
    for item in datasets:
        assert (root/item.attrib['file']).is_file()
    src = pv.PVDReader(registrationName=name, FileName=str(index))
    times = list(src.TimestepValues)
    assert len(times)==len(expected) and all(math.isclose(t,u) for t,u in zip(times,expected))
    for t in [times[0],times[len(times)//2],times[-1]]:
        src.UpdatePipeline(time=t)
        assert src.GetDataInformation().GetNumberOfPoints()>0
        assert scalar in src.PointData.keys(), src.PointData.keys()
        assert src.PointData[scalar].GetNumberOfComponents()==1
        if name=='particles':
            assert src.PointData['velocity'].GetNumberOfComponents()==3
    print(root.parent.name, name, len(times), 'times', times[0], times[-1],
          'final points', src.GetDataInformation().GetNumberOfPoints(), flush=True)
    return src,times


def scene(root, name, scalar, src, times, walls, target):
    partial=(root/'failure.json').is_file()
    summary={} if partial else json.loads((root/'summary.json').read_text())
    cfg=json.loads((root/'config.json').read_text())
    with (root/'steps.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    pv._DisableFirstRenderCameraReset()
    view = pv.GetActiveViewOrCreate('RenderView')
    scene = pv.GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()
    scene.AnimationTime = min(times, key=lambda t: abs(t-target))
    view.ViewTime=scene.AnimationTime
    view.ViewSize=[1440,700]
    view.OrientationAxesVisibility=0
    view.InteractionMode='2D'
    view.CameraParallelProjection=1
    view.UseColorPaletteForBackground=0
    view.Background=[.965,.978,.99]
    if walls:
        line=pv.Show(walls, view)
        line.ColorArrayName=["POINTS",""]
        line.DiffuseColor=[.13,.19,.25]
        line.AmbientColor=[.13,.19,.25]
        line.LineWidth=3
    disp=pv.Show(src,view)
    disp.Representation='Points'
    disp.RenderPointsAsSpheres=1
    pv.ColorBy(disp,('POINTS',scalar))
    lut=pv.GetColorTransferFunction(scalar)
    if scalar=='speed':
        peak=max(float(r['u_max']) for r in rows) if partial else summary['max_speed']
        lo,hi=0.,max(peak,1.e-9)
    else:
        lo=min(0.,min(float(r['p_min']) for r in rows))
        hi=max(0.,max(float(r['p_max']) for r in rows))
        if hi<=lo:hi=lo+1
    lut.RGBPoints=[lo,.04,.16,.42,lo+.23*(hi-lo),.025,.42,.77,
                   lo+.48*(hi-lo),.02,.69,.71,lo+.73*(hi-lo),.98,.73,.18,hi,.87,.16,.07]
    lut.ColorSpace='RGB'
    lut.RescaleTransferFunction(lo,hi)
    disp.SetScalarBarVisibility(view,True)
    bar=pv.GetScalarBar(lut,view)
    bar.WindowLocation='Any Location'
    bar.Orientation='Horizontal'
    bar.Position=[.265,.042]
    bar.ScalarBarLength=.47
    bar.RangeLabelFormat='%.3g'
    bar.AutomaticLabelFormat=0
    bar.LabelFormat='%.3g'
    bar.UseCustomLabels=1
    bar.CustomLabels=[lo+(hi-lo)*k/6 for k in range(7)]
    bar.Title='Speed (m/s)' if scalar=='speed' else 'Gauge pressure (Pa)'
    bar.ComponentTitle=''
    bar.TitleColor=[.09,.14,.2]
    bar.LabelColor=[.09,.14,.2]
    if scalar=='splash_size':
        lut.Annotations=['0','Continuum','1','Single','2','Pair','3','Triple','4','Four']
        lut.IndexedColors=[.12,.35,.52,.92,.22,.06,.95,.56,.03,.54,.20,.77,.05,.68,.39]
        lut.InterpretValuesAsCategories=1
        bar.Title='Detached particles'
        disp.RenderPointsAsSpheres=0
    if scalar=='surface':
        lut.Annotations=['0','Interior','1','Free surface']
        lut.IndexedColors=[.09,.36,.56,.98,.24,.08]
        lut.InterpretValuesAsCategories=1
        bar.Title='Classification'
        disp.RenderPointsAsSpheres=0
    stamp=pv.AnnotateTimeFilter(Input=src)
    stamp.Format=('Partial run   ' if partial else '')+'t = {time:.3f} s'
    label=pv.Show(stamp,view)
    label.WindowLocation='Upper Left Corner'
    label.Color=[.09,.14,.2]
    label.FontSize=16
    geometry=cfg['geometry']
    if scalar=='surface' and 'side_m' in geometry:
        width=height=2.45*geometry['side_m']
        cx=cy=0
    elif 'width_m' in geometry:
        width=geometry['width_m']
        height=geometry['height_m']
        if partial and cfg['case']=='dam_break':
            # Preserve the overtopping plume above the open tank.
            height=max(height,src.GetDataInformation().GetBounds()[3])
        cx=width/2;cy=height/2
    else:
        width=height=4.3*geometry['side_m']
        cx=cy=0
    scale=max(.64*height,.27*width)
    cy-=.105*scale
    view.CameraFocalPoint=[cx,cy,0]
    view.CameraPosition=[cx,cy,10*max(width,height)]
    view.CameraViewUp=[0,1,0]
    view.CameraParallelScale=scale
    disp.PointSize=max(4,min(18,round(.92*cfg['dp_m']*350/scale)))
    pv.SetActiveSource(src)
    pv.Render(view)
    pv.SaveScreenshot(str(root/(name+'.png')),view,ImageResolution=[1440,700])
    pv.SaveState(str(root/(name+'.pvsm')))


def process(root, selection, target):
    walls=None
    if (root/'walls.vtp').exists():
        walls=pv.XMLPolyDataReader(registrationName='Boundaries', FileName=[str(root/'walls.vtp')])
        walls.UpdatePipeline()
        assert walls.GetDataInformation().GetNumberOfCells()>0
    if selection=='splash':
        src,times=read(root,'particles','splash_size')
        scene(root,selection,'splash_size',src,times,walls,target)
        return
    if selection=='surface':
        src,times=read(root,'pressure','surface')
        scene(root,selection,'surface',src,times,walls,target)
        return
    for name,scalar in [('particles','speed'),('pressure','p_pa')]:
        if selection and selection!=name: continue
        src,times=read(root,name,scalar)
        if selection: scene(root,name,scalar,src,times,walls,target)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path,help='one dynamic directory or parent batch')
    parser.add_argument('--scene',choices=('particles','pressure','surface','splash'),help='save .pvsm and .png')
    parser.add_argument('--time',type=float)
    args=parser.parse_args()
    base=args.directory.resolve()
    roots=[base] if (base/'particles.pvd').is_file() else sorted(base.glob('*/dynamic'))
    if not roots: parser.error('no VTK time series found')
    if args.scene and len(roots)!=1: parser.error('render one dynamic directory per invocation')
    presets={'dam_break':.615,'rotating_square':1.45,'sloshing':3.6,'standing_wave':.3,
             'channel':10,'hydrostatic':1.6}
    for root in roots:
        target=args.time if args.time is not None else presets.get(root.parent.name,0)
        process(root,args.scene,target)
