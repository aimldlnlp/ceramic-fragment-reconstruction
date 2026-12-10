"""Apply the reconstruction evaluation criteria without exposing reference data to the runtime."""
import hashlib
from itertools import permutations
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import psutil
import torch

from ceramic.geometry import invert,pose_error,transform
from ceramic.reconstruction import infer
from ceramic.rim_matching import generate
from ceramic.seam_model import load_model
from scripts import compatibility_supervision as data
from scripts.evaluate_compatibility import measure

OUT = Path('outputs/reconstruction_evaluation')
FINAL = OUT/'independent'
RESERVED = Path('outputs/reconstruction_reference/reserved_groups.json')
GATE = Path('configs/reconstruction_criteria.json')
SOURCES = [*sorted(Path('ceramic').glob('*.py')),Path(__file__),Path('scripts/render_observations.py'),
           Path('scripts/compatibility_supervision.py'),Path('scripts/evaluate_compatibility.py'),Path('blender/create_plate.py'),
           RESERVED,GATE,Path('outputs/calibration/calibration.json'),Path('outputs/calibration/scene.xml'),
           data.OUT/'geometry_ablation.pt',data.OUT/'appearance.pt']


def source_hashes():
    return {p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES}


def symmetry(row,obs,ids,alternatives,scores,bounds):
    """Match whole layouts over observed-slot assignments of a repeated asset."""
    group=row['group']
    n=row['count']
    texture=cv2.imread(str(data.OUT/'assets'/data.asset_directory_name(group)/'ornament.png'))
    side=texture.shape[0]
    center=(side-1)/2
    yy,xx=np.indices(texture.shape[:2])
    mask=(yy-center)**2+(xx-center)**2 < (.47*side)**2
    # Count palette changes rather than penalizing subpixel antialiasing.
    rotated=cv2.warpAffine(texture,cv2.getRotationMatrix2D((center,center),360/n,1.),
                           (side,side),flags=cv2.INTER_NEAREST)
    disagreement=float(np.mean(np.any(abs(texture.astype(float)-rotated)>28,axis=2)[mask]))
    near=[]
    valid={i for i,(asset,_,_) in ids.items() if asset==group}
    for candidate,score in zip(alternatives,scores):
        if score<scores[0]-.08 or len(candidate)!=len(alternatives[0]):
            continue
        poses={int(i):np.array(v) for i,v in candidate.items()}
        if set(poses)!=valid:
            near.append(None)
            continue
        best=None
        # The anchor's global rotation is factored out. The remaining slots are
        # assigned together, and seam measurements follow that same assignment.
        for rest in permutations(range(1,n),len(poses)-1):
            slots=dict(zip(sorted(poses),(0,*rest),strict=True))
            mapped={}
            for i,slot in slots.items():
                asset,original,pose=ids[i]
                theta=(original-slot)*2*np.pi/n
                c,s=np.cos(theta),np.sin(theta)
                mapped[i]=(asset,slot,pose@transform(np.array([[c,-s],[s,c]]),np.zeros(2)))
            seams={}
            for i,a in slots.items():
                for j,b in slots.items():
                    if j<=i:continue
                    slot=a if (b+1)%n==a else b if (a+1)%n==b else None
                    if slot is not None:
                        points=np.array(bounds[slot])
                        seams[i,j]=np.concatenate([np.linspace(x,y,25) for x,y in zip(points[:-1],points[1:])])
            metrics=measure(poses,obs.contours,mapped,seams,row|{'symmetric':False})
            rms=metrics['seam_rms_mm']
            if rms is None:continue
            error=max(metrics['centroid_mm']/6,metrics['rotation_deg']/6,rms/5,metrics['max_overlap']/.05)
            if best is None or error<best[0]:
                best=error,metrics,slots
        near.append(None if best is None else dict(error=best[0],metrics=best[1],
                                                    slots={str(i):v for i,v in best[2].items()}))
    return dict(texture_rotational_disagreement=disagreement,alternatives=near,
                checked_equivalent=bool(disagreement<=.05 and near and all(v and v['error']<=1 for v in near)))


def evaluate(row,groups,h,saved):
    obs=data.observe(row,h)
    # Runtime supplied only the already saved predictions. Annotation stays here.
    ids,refs=data.annotations(row,obs,groups)
    poses={int(i):np.array(p) for i,p in saved['poses'].items()}
    metrics=measure(poses,obs.contours,ids,refs,row)
    geom=sym=None
    candidate_hits=set()
    correct_links=0
    if row['symmetric'] and poses:
        bounds=data.read(data.OUT/'assets'/data.asset_directory_name(row['group'])/'boundaries.json')
        sym=symmetry(row,obs,ids,saved['alternatives'],saved['info']['alternative_scores'],bounds)
        if sym['alternatives'] and sym['alternatives'][0]:
            geom=sym['alternatives'][0]['metrics']
    if not row['symmetric']:
        geom=metrics
        for c in generate(obs.contours)[0]:
            if data.label(c,obs.evidence(c)[2],obs,ids,refs,groups)[0]==1:
                candidate_hits.add((c.first,c.second))
        for i,j in saved['links']:
            if (i,j) not in refs:continue
            delta=invert(poses[i])@poses[j]
            angle,distance=pose_error(delta,ids[i][2]@invert(ids[j][2]),obs.contours[j].mean(0))
            if np.degrees(angle)<=6 and distance<=.006:correct_links+=1
    limits=data.read(GATE)['assembly']
    checks=dict(detection_identity=metrics['valid_observed']==row['visible']-int(row['case']=='distractor'),
        coverage=metrics['valid_selected']==metrics['valid_observed'],
        foreign_rejected=metrics['foreign_selected']==0 and metrics['unassociated_selected']==0,
        geometry=bool(geom and all(geom[k] is not None and geom[k]<=limits[v] for k,v in
                [('centroid_mm','max_centroid_error_mm'),('rotation_deg','max_rotation_error_deg'),
                 ('seam_rms_mm','max_reference_seam_rms_mm'),('max_overlap','max_overlap_fraction')])),
        candidate_recall=bool(row['symmetric'] or len(candidate_hits)==len(refs)),
        seam_selection=bool(row['symmetric'] or correct_links==len(saved['links'])==len(refs)),
        status=bool(saved['status']==('partial' if row['case'] in ('missing','distractor') else 'complete')
                  or (row['symmetric'] and saved['status']=='ambiguous' and sym and sym['checked_equivalent'])))
    return dict(group=row['group'],case=row['case'],status=saved['status'],checks=checks,
                passed=all(checks.values()),metrics=metrics,geometry=geom,symmetry=sym,
                candidate_recall_numerator=len(candidate_hits) if not row['symmetric'] else None,
                candidate_recall_denominator=len(refs) if not row['symmetric'] else None,
                correct_links=correct_links if not row['symmetric'] else None)


def freeze():
    h,groups=data.context()
    rows=[]
    for row in data.observations():
        if row['split']=='validation':
            saved=data.read(OUT/'refined'/f'{row["group"]}.json')
            rows.append(evaluate(row,groups,h,saved))
    data.write(OUT/'development_gate.json',rows)
    for row in rows:
        print(row['group'],row['checks'],None if row['symmetry'] is None else
              [v['error'] if v else None for v in row['symmetry']['alternatives']])
    if not all(row['passed'] for row in rows):
        return
    reservation=data.read(RESERVED)
    originals=data.read(data.OUT/'groups.json')
    for key in ('group','seed'):
        if {x[key] for x in reservation}&{x[key] for x in originals}:
            raise ValueError(f'Reserved {key} collision')
    # Freeze all generation choices before building or reading any final RGB.
    data.write(OUT/'frozen_final.json',dict(hashes=source_hashes(),groups=reservation,
              symmetric_rule='Whole-layout slot assignment; ambiguous requires only near geometry/appearance-equivalent alternatives.',
              generation='Existing deterministic CPU scene with within-final donors. Ambiguous group removes two separated symmetric wedges.',
              no_tuning=True))
    FINAL.mkdir(exist_ok=False)
    data.write(FINAL/'groups.json',reservation)


def final():
    frozen=data.read(OUT/'frozen_final.json')
    if frozen['hashes']!=source_hashes() or frozen['groups']!=data.read(FINAL/'groups.json'):
        raise RuntimeError('Freeze mismatch')
    model=load_model(data.OUT/'geometry_ablation.pt')
    data.OUT=FINAL
    h,groups=data.context()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rows=[]
    for row in data.observations():
        if row['split']!='test' or any(source not in groups for source in row['sources']):
            raise ValueError('Final sources are not independent')
        rgb=cv2.cvtColor(cv2.imread(row['image']),cv2.COLOR_BGR2RGB)
        start=time.perf_counter()
        _,states,info=infer(rgb,h,model)
        elapsed=time.perf_counter()-start
        memory=psutil.Process().memory_info()
        alternatives=[{str(i):p.tolist() for i,p in s.poses.items()} for s in states]
        saved=dict(image=row['image'],status=info['status'],info=info,seconds=elapsed,
                   peak_bytes=getattr(memory,'peak_wset',memory.rss),
                   poses=alternatives[0] if alternatives else {},alternatives=alternatives,
                   links=states[0].links if states else [])
        data.write(FINAL/f'{data.asset_directory_name(row["group"])}_prediction.json',saved)
        result=evaluate(row,groups,h,saved)
        rows.append(result)
        data.write(FINAL/f'{data.asset_directory_name(row["group"])}_evaluation.json',result)
        print(row['group'],result['checks'],flush=True)
    data.write(FINAL/'evaluation.json',rows)


if __name__=='__main__':
    if sys.argv[1:]==['--development']:
        freeze()
    elif sys.argv[1:]==['--final']:
        final()
    else:
        raise SystemExit('Use --development or --final')
