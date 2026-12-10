"""Offline supervision and evaluation for the grouped pilot."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from ceramic.geometry import apply,invert,pose_error,transform
from ceramic.rim_matching import generate
from ceramic.seam_observation import Observation

OUT = Path('outputs/compatibility_study')


def asset_directory_name(identifier):
    """Map historical group IDs to the published asset directory names."""
    return identifier.replace('phase06_final_', 'evaluation_case_', 1)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def write(path,value):
    with Path(path).open('x',encoding='utf8') as stream:
        json.dump(value,stream,indent=2,allow_nan=False)


def observations():
    return read(OUT/'observations.json')['records']


def context():
    h = np.array(read('outputs/calibration/calibration.json')['H_image_to_plane'])
    groups = {row['group']:row for row in read(OUT/'groups.json')}
    return h,groups


def observe(row,h):
    rgb = cv2.cvtColor(cv2.imread(row['image']),cv2.COLOR_BGR2RGB)
    return Observation(rgb,h)


def annotations(row,obs,groups):
    """Associate observed masks with independent labels after observations are processed."""
    with np.load(row['annotation']) as ann:
        instance, assets, indices = ann['instance'],ann['asset'],ann['fragment']
        rotations,positions = ann['rot'],ann['pos']
    iou = np.array([[np.count_nonzero((mask>0)&(instance==i+1))/
                     max(1,np.count_nonzero((mask>0)|(instance==i+1)))
                     for i in range(len(indices))] for mask in obs.masks]).reshape(len(obs.masks),len(indices))
    seen,truth = linear_sum_assignment(-iou)
    identities = {}
    for det,i in zip(seen,truth):
        if iou[det,i] < .5:
            continue
        yaw = np.arctan2(rotations[i,1,0],rotations[i,0,0])
        c,s = np.cos(yaw),np.sin(yaw)
        identities[det] = (str(assets[i]),int(indices[i]), transform(np.array([[c,-s],[s,c]]),positions[i]))
    boundaries = {asset:read(OUT/'assets'/asset_directory_name(asset)/'boundaries.json')
                  for asset in set(map(str,assets))}
    references = {}
    for a,(asset,i,_) in identities.items():
        for b,(other,j,_) in identities.items():
            if b <= a or asset != other:
                continue
            n=groups[asset]['count']
            index = i if (j+1)%n == i else j if (i+1)%n == j else None
            if index is not None:
                seam = np.array(boundaries[asset][index])
                references[a,b] = np.concatenate([np.linspace(u,v,25) for u,v in zip(seam[:-1],seam[1:])])
    return identities,references


def label(candidate, matched, obs, identities, references, groups):
    a,b = candidate.first,candidate.second
    if a not in identities or b not in identities:
        return -1,'unassociated'
    asset,i,pose_a = identities[a]
    other,j,pose_b = identities[b]
    if asset != other:
        return 0,'unrelated'
    if groups[asset]['symmetric']:
        return -1,'symmetry_abstention'
    seam = references.get((a,b))
    if seam is None:
        return 0,'nonadjacent'
    relative = transform(candidate.rotation,candidate.translation)
    angle,dist = pose_error(relative,pose_a@invert(pose_b),obs.contours[b].mean(axis=0))
    if angle > np.deg2rad(6) or dist > .006:
        return 0,'wrong_pose'
    aa,bb = apply(invert(pose_a),matched[0]),apply(invert(pose_b),matched[1])
    tree = cKDTree(seam)
    good = ((tree.query(aa)[0] < .004)&(tree.query(bb)[0] < .004)&(np.linalg.norm(aa-bb,axis=1) < .005))
    if int(good.sum()) < 8:
        return 0,'wrong_boundary'
    return 1,'verified_seam'


def extract(row,h,groups):
    obs = observe(row,h)
    candidates,_ = generate(obs.contours,top_k=5)
    evidence = [obs.evidence(c) for c in candidates]
    identities,references = annotations(row,obs,groups)
    labels = [label(c,e[2],obs,identities,references,groups) for c,e in zip(candidates,evidence)]
    patches = np.array([e[0] for e in evidence],np.float32).reshape(-1,8,4,32)
    geometry = np.array([e[1] for e in evidence],np.float32).reshape(-1,5)
    return obs,candidates,patches,geometry,labels,identities,references
