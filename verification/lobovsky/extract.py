"""Recover measurements from vector plots of arXiv:1308.0115 (pdfplumber 0.11.9).
Usage: python3 verification/lobovsky/extract.py build/bench/lobo.pdf
No scanning of raster figures. No network or original PDF required for later audits.
"""
import csv
import hashlib
import math
import sys
from pathlib import Path
from itertools import groupby
import pdfplumber

root=Path(__file__).resolve().parent
pdf=Path(sys.argv[1])
if hashlib.sha256(pdf.read_bytes()).hexdigest()!='728f41739f61e6d8a6d68a6d481dbdeb701b003332188e01416775a6a87c0509':
    raise ValueError('Different PDF: recheck axis calibration and vector path IDs')
H,g,rho=.3,9.81,1000.
tau=math.sqrt(H/g)


def series(page,indices,x0,t0,xscale,y0,yscale,color):
    pts=[]
    for i in indices:
        c=page.curves[i]
        assert c['stroking_color']==color
        for x,y in c['pts']:
            pts.append(((t0+(x-x0)/xscale)*tau,(y0-y)/yscale))
    # PostScript quantization can make a vertical trace double back by a
    # fraction of a millisecond. Average repeated abscissae, do not offset time.
    values=[]
    for x,grp in groupby(sorted(pts),key=lambda pt:pt[0]):
        y=[pt[1] for pt in grp]
        values.append((x,sum(y)/len(y)))
    return values


def sampled(values,start,stop,step):
    k=0
    for i in range(start,stop+1,step):
        t=i*.001
        if not values[0][0]-1.e-5<=t<=values[-1][0]+1.e-5:
            raise ValueError((t,values[0],values[-1]))
        t=min(max(t,values[0][0]),values[-1][0])
        while values[k+1][0]<t:
            k+=1
        a,b=values[k]
        c,d=values[k+1]
        yield b+(d-b)*(t-a)/(c-a)


def save(name,header,cols):
    with (root/name).open('w',newline='') as fp:
        w=csv.writer(fp,lineterminator='\n')
        w.writerow(header)
        w.writerows(zip(*cols))


with pdfplumber.open(pdf) as doc:
    # x and y in PDF points from top left. Fig 12 left x: [0,3], y: [0,4].
    front=series(doc.pages[17],[28,29],106.283,0,(284.805-106.283)/3,482.777,
                 (482.777-357.618)/4,(1.,0.,0.))
    assert abs(front[-1][1]*H-1.01)<.002
    # Fig 16 H1..4, all blue. H3 and H4 calibrated using tick intervals.
    params=[(9,110.920,283.165,194.940,109.740),(23,309.266,481.511,193.256,107.390/.9),
            (37,110.329,283.123,334.156,(334.156-232.743)/.8),
            (48,309.266,481.511,333.559,107.390/.85)]
    heights=[series(doc.pages[21],[i,i+1],x,0,(end-x)/14,y,dy,(0.,0.,1.)) for i,x,end,y,dy in params]
    times=range(0,1501,10)
    cols=[[f'{t*.001:.3f}' for t in times],
          [f'{v*H:.5f}' for v in sampled(front,0,450,10)]+['']*(len(times)-46)]
    cols.extend([[f'{v*H:.5f}' for v in sampled(q,0,1500,10)] for q in heights])
    save('kinematics.csv',['t_s','gate_distance_m','H1_m','H2_m','H3_m','H4_m'],cols)
    # Fig 17 top panel, centerline sensors, excluding off-axis sensor 2L.
    # 1 ms sampling for time-history comparisons only. Table 2 is separate.
    cols=[[f'{t*.001:.3f}' for t in range(300,1201)]]
    for i,j,col in [(0,130,0.),(130,269,(0.,0.,1.)),(269,400,(1.,0.,0.)),(400,533,(1.,0.,1.))]:
        p=series(doc.pages[23],range(i,j),168.087,2,(458.302-168.087)/5,
                 240.188,(240.188-87.939)/3,col)
        cols.append([round(v*rho*g*H) for v in sampled(p,300,1200,1)])
    save('typical.csv',['t_s','P1_Pa','P2_Pa','P3_Pa','P4_Pa'],cols)
