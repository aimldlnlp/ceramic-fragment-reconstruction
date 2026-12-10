"""Evaluate the rotationally repeated validation plate over legal whole layouts."""
from itertools import permutations
from pathlib import Path
import numpy as np
from ceramic.geometry import transform
from scripts.evaluate_compatibility import measure
from scripts.compatibility_supervision import OUT,context,observations,observe,annotations,read,write

RUN=Path('outputs/reconstruction_reference')
row=next(r for r in observations() if r['group']=='plate_pilot_15' and r['split']=='validation')
h,groups=context()
obs=observe(row,h)
ids,_=annotations(row,obs,groups)
boundaries=read(OUT/'assets'/row['group']/'boundaries.json')
n=row['count']


def evaluate(saved):
    poses={int(k):np.array(v) for k,v in saved['poses'].items()}
    if set(poses)!=ids.keys() or len(poses)!=n:
        return None
    best=None
    for slots in permutations(range(n)):
        if slots[0]!=0:  # the remaining global rotation is absorbed by registration
            continue
        assigned=dict(zip(sorted(ids),slots,strict=True))
        equivalents={}
        for i,(asset,original,pose) in ids.items():
            a=(original-assigned[i])*2*np.pi/n
            c,s=np.cos(a),np.sin(a)
            equivalents[i]=(asset,assigned[i],pose@transform(np.array([[c,-s],[s,c]]),np.zeros(2)))
        references={}
        for i,a in assigned.items():
            for j,b in assigned.items():
                if j<=i: continue
                boundary = a if (b+1)%n==a else b if (a+1)%n==b else None
                if boundary is not None:
                    points=np.array(boundaries[boundary])
                    references[i,j]=np.concatenate([np.linspace(x,y,25) for x,y in zip(points[:-1],points[1:])])
        metrics=measure(poses,obs.contours,equivalents,references,row|{'symmetric':False})
        error=max(metrics['rotation_deg']/6,metrics['centroid_mm']/6,metrics['seam_rms_mm']/5)
        if best is None or error<best[0]:
            best=error,assigned,metrics
    return None if best is None else dict(normalized_max_error=best[0],slots={str(i):slot for i,slot in best[1].items()},metrics=best[2])


result={name:evaluate(read(RUN/name/'plate_pilot_15.json')) for name in ('iteration1','iteration2')}
write(RUN/'symmetry_validation.json',result)
print(result)
