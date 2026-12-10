"""Select bounded assemblies using distinct, measured complementary seams."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ceramic.geometry import apply, invert, pose_error, transform
from ceramic.global_assembly import State
from ceramic.matching import overlap_fraction
from ceramic.pose_graph import optimize
from ceramic.rim import select_rims
from ceramic.rim_matching import generate
from ceramic.seam_model import probabilities
from ceramic.seam_refinement import refine_observed
from ceramic.seam_observation import Observation


@dataclass(frozen=True)
class Seam:
    i: int
    j: int
    pose: np.ndarray
    inverse: np.ndarray
    sides: tuple
    confidence: float
    score: float


def canonical(poses):
    """Choose one gauge for each placed subset, independent of the search root."""
    inverse = invert(poses[min(poses)])
    return {i: inverse@pose for i, pose in poses.items()}


def equivalent(lhs, rhs, centers):
    if lhs.keys()!=rhs.keys():
        return False
    for i in lhs:
        angle, distance = pose_error(lhs[i],rhs[i],centers[i])
        if angle>np.deg2rad(5) or distance>.005:
            return False
    return True


def seam_fit(obs, rims, centers, i, j, pose):
    """Measure opposing fracture-boundary samples, excluding shared rim proximity."""
    aa,bb = obs.curves[i],obs.curves[j]
    rotated = apply(pose,bb)
    d,nearest = obs.trees[i].query(rotated)
    facing = np.sum(obs.normals[i][nearest]*(obs.normals[j]@pose[:2,:2].T),axis=1)
    r1 = np.linalg.norm(aa[nearest]-rims[i].center,axis=1)/rims[i].radius
    r2 = np.linalg.norm(bb-rims[j].center,axis=1)/rims[j].radius
    good = (d<.004)&(facing<-.2)&(r1>.20)&(r1<.91)&(r2>.20)&(r2<.91)
    index = np.flatnonzero(good)
    if len(index)<8:
        return None
    inward = []
    fractions = []
    for k,indices in ((i,nearest[index]),(j,index)):
        x,y = centers[k]-rims[k].center
        points = obs.curves[k]-rims[k].center
        cross = x*points[:,1]-y*points[:,0]
        median = np.median(cross[indices])
        if abs(median)<.00015 or np.mean(np.sign(cross[indices])==np.sign(median))<.75:
            return None
        side = 1 if median>0 else -1
        inward.append(side)
        radius = np.linalg.norm(points,axis=1)/rims[k].radius
        ownership = (radius>.20)&(radius<.91)&(cross*side>0)
        matched = np.unique(indices)
        fractions.append(float(np.count_nonzero(ownership[matched])/max(1,np.count_nonzero(ownership))))
    if inward[0]==inward[1]:
        return None
    span = min(np.ptp(r1[index]),np.ptp(r2[index]))
    if span<.35:
        return None
    rms = float(np.sqrt(np.mean(d[index]**2)))
    return tuple(inward),min(fractions),rms,int(len(index))


def infer(rgb, homography, model, *, learned=True):
    """Use only an RGB observation, calibration and a resident CPU model."""
    obs = Observation(rgb,homography)
    contours = obs.contours
    if len(contours)<2 or len(contours)>8:
        return contours,[],dict(status='rejected',reason='requires 2–8 observed contours')
    try:
        rims = select_rims(contours)
    except ValueError:
        return contours,[],dict(status='rejected',reason='unsupported rim prior')
    centers = [curve.mean(axis=0) for curve in obs.curves]
    candidates,counts = generate(contours)
    evidence = [obs.evidence(c) for c in candidates]
    scores = probabilities(model,np.stack([e[0] for e in evidence]),np.stack([e[1] for e in evidence])) if evidence and learned else np.full(len(candidates),.55)
    seams = []
    for c,confidence in zip(candidates,scores):
        pose = transform(c.rotation,c.translation)
        fit = seam_fit(obs,rims,centers,c.first,c.second,pose)
        if fit is None:
            continue
        sides,coverage,rms,_ = fit
        # Pre-refinement is permissive about contour error. Require substantial bilateral
        # evidence after pose adjustment, including on auxiliary edges.
        if coverage < .55:
            continue
        seams.append(Seam(c.first,c.second,pose,invert(pose),sides,float(confidence),
                          coverage-100*rms+.20*(confidence-.55)))
    if not seams:
        return contours,[],dict(status='rejected',reason='no opposing fracture seam',**counts)

    beams = [(State({i:np.eye(3)},[],0.),frozenset()) for i in range(len(contours))]
    finalists = []
    for _ in range(1,len(contours)):
        expanded = []
        for state,occupied in beams:
            for seam in seams:
                i,j = seam.i,seam.j
                if (i in state.poses)==(j in state.poses):
                    continue
                sockets = frozenset(zip((i,j),seam.sides))
                if sockets&occupied:
                    continue
                if i in state.poses:
                    anchor,new,relative = i,j,seam.pose
                else:
                    anchor,new,relative = j,i,seam.inverse
                pose = state.poses[anchor]@relative
                contour = apply(pose,contours[new])
                overlap = sum(overlap_fraction(contour,apply(p,contours[k])) for k,p in state.poses.items())
                if overlap>.30:
                    continue
                poses = canonical(state.poses | {new:pose})
                expanded.append((State(poses,state.edges+[(i,j,seam.pose)],state.score+seam.score-overlap),
                                 occupied|sockets))
        expanded.sort(key=lambda v:v[0].score,reverse=True)
        beams = []
        for state,occupied in expanded:
            if any(occupied==used and equivalent(state.poses,prior.poses,centers) for prior,used in beams):
                continue
            beams.append((state,occupied))
            if len(beams)==16:
                break
        if not beams:
            break
        finalists.extend(beams[:4])

    accepted = []
    rejected = {'optimizer':0,'overlap':0,'seam':0}
    by_pair = {}
    for seam in seams:
        by_pair.setdefault((seam.i,seam.j),[]).append(seam)

    def verify(poses):
        moved = {i:apply(p,contours[i]) for i,p in poses.items()}
        overlap = max(overlap_fraction(moved[i],moved[j]) for i in poses for j in poses if i<j)
        if overlap>.05:
            rejected['overlap']+=1
            return None
        actual = []
        occupied = set()
        score = 0.
        for i in poses:
            for j in poses:
                if i>=j:
                    continue
                relative = invert(poses[i])@poses[j]
                fit = seam_fit(obs,rims,centers,i,j,relative)
                if fit is None:
                    continue
                sides,coverage,rms,n = fit
                if coverage < .64:
                    continue
                sockets = set(zip((i,j),sides))
                if occupied&sockets:
                    continue
                choices = [s for s in by_pair.get((i,j),[]) if s.sides==sides]
                if not choices:
                    continue
                near = min(choices,key=lambda s:sum(pose_error(relative,s.pose,centers[j])))
                angle,distance = pose_error(relative,near.pose,centers[j])
                if angle>np.deg2rad(8) or distance>.012:
                    continue
                actual.append((i,j,relative,n,rms,coverage))
                occupied |= sockets
                score += coverage-100*rms+.20*(near.confidence-.55)
        graph = {min(poses)}
        for _ in poses:
            for i,j,*_ in actual:
                if i in graph or j in graph:
                    graph.update((i,j))
        if graph!=poses.keys():
            rejected['seam']+=1
            return None
        return State(poses,[(i,j,p) for i,j,p,_,_,_ in actual],score-overlap),actual,overlap

    for state,_ in finalists:
        poses,fit = optimize(state.poses,state.edges,contours)
        if not fit['success'] or fit['residual_rms_m']>.004:
            rejected['optimizer']+=1
            continue
        verified = verify(poses)
        if verified is not None:
            accepted.append(verified)

    # Completion starts from the best observed component. Each new pose is checked
    # jointly, with the entire component free to move subject to the same seam gates.
    completion = []
    if accepted:
        incumbent = max(accepted,key=lambda item:item[0].score)
        while 3 <= len(incumbent[0].poses) < len(contours):
            state,actual,_ = incumbent
            prior_edges = []
            occupied = set()
            for i,j,pose,*_ in actual:
                fit = seam_fit(obs,rims,centers,i,j,pose)
                side = fit[0]
                prior_edges.append((i,j,side))
                occupied.update(zip((i,j),side))
            additions = []
            for seam in seams:
                i,j = seam.i,seam.j
                if (i in state.poses)==(j in state.poses) or occupied.intersection(zip((i,j),seam.sides)):
                    continue
                anchor,new,relative = (i,j,seam.pose) if i in state.poses else (j,i,seam.inverse)
                pose = state.poses[anchor]@relative
                overlap = sum(overlap_fraction(apply(p,contours[k]),apply(pose,contours[new]))
                              for k,p in state.poses.items())
                if overlap <= .30:
                    additions.append((seam.score-overlap,new,pose,seam))
            additions.sort(key=lambda entry:entry[0],reverse=True)
            extensions = []
            for _,new,pose,seam in additions[:2]:
                trial = canonical(state.poses | {new:pose})
                refined,support = refine_observed(trial,prior_edges+[(seam.i,seam.j,seam.sides)],obs,rims)
                verified = verify(refined) if support else None
                attachment = [coverage for i,j,_,_,_,coverage in verified[1] if new in (i,j)] if verified else []
                # A leaf extension has no second seam to corroborate it. Compare its
                # coverage to the typical seam of the existing component.
                reference = float(np.median([coverage for *_,coverage in actual]))
                required = max(.64,.85*reference)
                if len(attachment)==1 and attachment[0]<required:
                    verified = None
                completion.append(dict(fragment=new,seed_pair=[seam.i,seam.j],support=support,
                                       attachment=attachment,required_if_single=required,
                                       accepted=verified is not None))
                if verified is not None and verified[0].score>state.score:
                    extensions.append(verified)
            if not extensions:
                break
            accepted.extend(extensions)
            incumbent = max(extensions,key=lambda item:item[0].score)

    accepted.sort(key=lambda a:a[0].score,reverse=True)
    distinct = []
    for item in accepted:
        if not any(equivalent(item[0].poses, prior[0].poses,centers) for prior in distinct):
            distinct.append(item)
    if not distinct:
        return contours,[],dict(status='rejected',reason='no defensible assembly',**counts,rejected=rejected)
    best,actual,overlap = distinct[0]
    # A nested partial is not a competing pose when all its included pieces agree.
    comparable = [s for s,_,_ in distinct[1:]
                  if len(s.poses)>=len(best.poses) or not s.poses.keys()<best.poses.keys()
                  or not equivalent(s.poses,canonical({i:best.poses[i] for i in s.poses}),centers)]
    margin = float(best.score-comparable[0].score) if comparable else None
    status = ('ambiguous' if margin is not None and margin<.08 else
              'partial' if len(best.poses)<len(contours) or len(actual)<len(best.poses) else 'complete')
    return contours,[v[0] for v in distinct],dict(status=status,**counts,seam_candidates=len(seams),
        finalists=len(finalists),completion=completion,rejected=rejected,accepted=len(accepted),distinct=len(distinct),margin=margin,
        alternative_scores=[float(s.score) for s,_,_ in distinct],
        withheld=sorted(set(range(len(contours)))-best.poses.keys()),overlap=overlap,
        observed_seams=[dict(pair=[i,j],support=n,rms_mm=1000*rms,bilateral_coverage=coverage) for i,j,_,n,rms,coverage in actual])
