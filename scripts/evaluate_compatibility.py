"""Frozen paired comparison; each method receives the same RGB and calibration."""
import hashlib
import json
from pathlib import Path
import statistics
import time

import cv2
import numpy as np
import psutil
import torch

from ceramic.geometry import apply,invert,pose_error,transform
from ceramic.matching import overlap_fraction,rigid
from ceramic.pipeline import infer
from ceramic.pose_graph import optimize
from ceramic.seam_model import load_model,probabilities
from scripts.compatibility_supervision import OUT,context,extract,observations,read,write
from scripts.train_compatibility import pr


FILES = ['ceramic/rim_matching.py','ceramic/global_assembly.py','ceramic/pose_graph.py','ceramic/pipeline.py',
         'ceramic/perception.py','ceramic/seam_observation.py','ceramic/seam_model.py',
         'scripts/evaluate_compatibility.py','scripts/compatibility_supervision.py','scripts/train_compatibility.py',
         str(OUT/'appearance.pt'),str(OUT/'geometry_ablation.pt'),str(OUT/'observations.json'),
         str(OUT/'groups.json'),str(OUT/'appearance_training.json'),str(OUT/'geometry_ablation_training.json'),
         'configs/reconstruction_criteria.json','outputs/calibration/calibration.json']


def hashes():
    return {p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in FILES}


def freeze():
    thresholds = {name:read(OUT/f'{name}_training.json')['threshold'] for name in ('appearance','geometry_ablation')}
    h,groups = context()
    values, labels = [],[]
    for row in observations():
        if row['split']=='validation':
            _,c,_,_,y,_,_ = extract(row,h,groups)
            values.extend(x.seam_support for x in c)
            labels.extend(z[0] for z in y)
    values,labels = np.array(values),np.array(labels)
    def f1(cut):
        row = pr(values,labels,cut)
        p,r = row['precision'],row['recall']
        return 2*p*r/max(1e-9,p+r)
    thresholds['classical'] = int(max(np.unique(values),key=f1))
    write(OUT/'frozen.json',dict(hashes=hashes(),thresholds=thresholds,split='test',
        methods=['classical','seam_aware','learned'],preview_group='plate_pilot_20',
        search='Same top five, beam 16, pose refinement; only tree edge score changes in learned.',
        note='Candidate-ranking comparison. Reconstruction evaluation is separate.'))


def measure(poses, contours, identities, references, group):
    valid = {i for i,(asset,_,_) in identities.items() if asset==group['group']}
    chosen = set(poses)
    result = dict(selected=len(chosen),valid_selected=len(chosen&valid),valid_observed=len(valid),
                  valid_rejected=len(valid-chosen),foreign_selected=len(chosen&identities.keys()-valid),
                  unassociated_selected=len(chosen-identities.keys()),max_overlap=None,centroid_mm=None,
                  rotation_deg=None,seam_rms_mm=None,symmetry_abstention=group['symmetric'])
    if len(chosen)>1:
        result['max_overlap'] = max(overlap_fraction(apply(poses[i],contours[i]),apply(poses[j],contours[j]))
                                    for i in chosen for j in chosen if i<j)
    ids = sorted(chosen&valid)
    if len(ids)<2 or group['symmetric']:
        return result
    origins = {i:invert(identities[i][2]) for i in ids}
    centers = {i:contours[i].mean(axis=0) for i in ids}
    r,t,_ = rigid(np.array([apply(poses[i],centers[i]) for i in ids]),
                  np.array([apply(origins[i],centers[i]) for i in ids]))
    gauge = transform(r,t)
    errors = np.array([pose_error(gauge@poses[i],origins[i],centers[i]) for i in ids])
    result['centroid_mm'] = float(1000*max(errors[:,1]))
    result['rotation_deg'] = float(np.degrees(max(errors[:,0])))
    distances = [np.linalg.norm(apply(poses[i]@identities[i][2],points)-
                                apply(poses[j]@identities[j][2],points),axis=1)
                 for (i,j),points in references.items() if i in ids and j in ids]
    if distances:
        result['seam_rms_mm'] = float(1000*max(np.sqrt(np.mean(d*d)) for d in distances))
    return result


def oracle(candidates,labels,obs,identities,references,row):
    edges = {}
    for c,(y,_) in zip(candidates,labels):
        if y==1:
            ij = c.first,c.second
            ref = identities[ij[0]][2]@invert(identities[ij[1]][2])
            pose = transform(c.rotation,c.translation)
            a,d = pose_error(pose,ref,obs.contours[ij[1]].mean(axis=0))
            error = .10*a+d
            if ij not in edges or error < edges[ij][0]:
                edges[ij] = error,pose
    if not edges:
        return None
    poses = {min(i for e in edges for i in e):np.eye(3)}
    while True:
        size = len(poses)
        for (i,j),(_,pose) in edges.items():
            if i in poses and j not in poses:
                poses[j] = poses[i]@pose
            elif j in poses and i not in poses:
                poses[i] = poses[j]@invert(pose)
        if len(poses)==size:
            break
    usable = [(i,j,pose) for (i,j),(_,pose) in edges.items() if i in poses and j in poses]
    refined,info = optimize(poses,usable,obs.contours)
    return dict(edges=len(edges),raw=measure(poses,obs.contours,identities,references,row),
                refined=measure(refined,obs.contours,identities,references,row),optimizer=info)


def compare():
    frozen = read(OUT/'frozen.json')
    if hashes()!=frozen['hashes']:
        raise RuntimeError('Frozen sources, data or model do not match')
    if (OUT/'evaluation.json').exists():
        raise FileExistsError(OUT/'evaluation.json')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    h,groups = context()
    models = {name:load_model(OUT/f'{name}.pt') for name in ('appearance','geometry_ablation')}
    rows, all_labels, all_scores = [],[],{name:[] for name in (*models,'classical')}
    for row in observations():
        if row['split']!='test':
            continue
        assert all(groups[g]['split']=='test' for g in row['sources'])
        rgb = cv2.cvtColor(cv2.imread(row['image']),cv2.COLOR_BGR2RGB)
        predictions = {}
        for method in frozen['methods']:
            start = time.perf_counter()
            contours,states,info = infer(rgb,h,seam_aware=method=='seam_aware',
                                          seam_model=models['appearance'] if method=='learned' else None)
            memory = psutil.Process().memory_info()
            predictions[method] = (states,info,time.perf_counter()-start,
                                   getattr(memory,'peak_wset',memory.rss),memory.rss)
        # Ground truth is first read after the three actual runtime calls.
        obs,candidates,patches,geometry,labels,ids,refs = extract(row,h,groups)
        y = np.array([v[0] for v in labels])
        scores = {name:probabilities(m,patches,geometry) for name,m in models.items()}
        scores['classical'] = np.array([c.seam_support for c in candidates])
        comparable = {} if row['symmetric'] else refs
        hits = {(c.first,c.second) for c,v in zip(candidates,y) if v==1}
        ranking = {}
        for name,values in scores.items():
            all_scores[name].extend(values.tolist())
            top1 = 0
            for i,j in comparable:
                subset = [k for k,c in enumerate(candidates) if (c.first,c.second)==(i,j) and y[k]>=0]
                if subset:
                    top1 += int(y[max(subset,key=lambda k:values[k])]==1)
            ranking[name] = dict(top1_correct=top1,total=len(comparable),
                                 **pr(values,y,frozen['thresholds'][name]))
        all_labels.extend(y.tolist())
        methods = {}
        for name,(states,info,elapsed,peak,rss) in predictions.items():
            poses = states[0].poses if states else {}
            links = states[0].links if states else []
            correct = 0
            for i,j,relative in states[0].edges if states else ():
                if (i,j) in comparable:
                    error=pose_error(relative,ids[i][2]@invert(ids[j][2]),obs.contours[j].mean(0))
                    correct += int(error[0]<=np.deg2rad(6) and error[1]<=.006)
            methods[name] = dict(status=info['status'],accepted=info['accepted'],elapsed_seconds=elapsed,
                process_peak_bytes=peak,process_rss_bytes=rss,links=links,correct_pose_links=correct if comparable else None,
                **measure(poses,contours,ids,refs,row))
            if name=='learned' and poses and row['group']==frozen['preview_group']:
                write(OUT/'preview_input.json',dict(image=row['image'],status=info['status'],
                      poses={str(i):p.tolist() for i,p in poses.items()}))
        result = dict(group=row['group'],case=row['case'],ranking=ranking,
                      seam_candidate_hits=len(hits),comparable_true_seams=len(comparable),
                      symmetry_abstention=row['symmetric'],candidate_count=len(candidates),
                      oracle=oracle(candidates,labels,obs,ids,refs,row),methods=methods)
        rows.append(result)
        write(OUT/f'eval_{row["group"]}.json',result)
        print(row['group'],[(name,v['valid_selected'],v['foreign_selected']) for name,v in methods.items()],flush=True)
    ranking = {name:pr(np.array(values),np.array(all_labels),frozen['thresholds'][name]) for name,values in all_scores.items()}
    write(OUT/'evaluation.json',dict(ranking=ranking,scenes=rows,
          peak_scope='Peak working set is cumulative in the shared worker; RSS sampled after each inference.'))


if __name__=='__main__':
    import sys
    if sys.argv[1:] == ['--freeze']:
        freeze()
    elif not sys.argv[1:]:
        compare()
    else:
        raise SystemExit('Usage: python -m scripts.evaluate_compatibility [--freeze]')
