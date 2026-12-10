"""Bounded candidate-graph search with joint refinement and strict final checks."""
from dataclasses import dataclass
import numpy as np
from ceramic.geometry import apply,invert,pose_error,transform
from ceramic.matching import overlap_fraction
from ceramic.pose_graph import optimize
from ceramic.rim_matching import generate
from scipy.spatial import cKDTree


def seam_conflict(poses, edges, contours):
    """Detect reuse of the same sampled boundary by distinct neighbours."""
    used = {}
    for a, b, _ in edges:
        pa, pb = apply(poses[a], contours[a]), apply(poses[b], contours[b])
        distance, nearest = cKDTree(pa).query(pb)
        ids_b = set(np.flatnonzero(distance < .004).tolist())
        ids_a = set(nearest[list(ids_b)].tolist()) if ids_b else set()
        for fragment, indices in ((a, ids_a), (b, ids_b)):
            if len(indices) < 8:
                continue
            if any(len(indices & previous) / min(len(indices), len(previous)) > .5
                   for previous in used.get(fragment, [])):
                return True
            used.setdefault(fragment, []).append(indices)
    return False


@dataclass
class State:
    poses: dict[int,np.ndarray]
    edges: list[tuple[int,int,np.ndarray]]
    score: float

    @property
    def links(self) -> list[tuple[int,int]]:
        return [(a,b) for a,b,_ in self.edges]


def solve_global(contours: list[np.ndarray], beam_width: int = 16, *, seam_aware: bool = False,
                 ranker=None) -> tuple[list[State],dict]:
    """Return observational hypotheses, never simulator labels or a claimed complete artifact."""
    if not contours:
        return [],dict(status='rejected',reason='no fragments')
    if not 1<=beam_width<=16:
        raise ValueError('beam width must be within 1..16')
    candidates,counts=generate(contours,top_k=5)
    weights = {} if ranker is None else {id(c): float(p) for c,p in zip(candidates,ranker(candidates),strict=True)}
    groups={}
    for c in candidates:
        groups.setdefault((c.first,c.second),[]).append(c)
    beams=[State({0:np.eye(3)},[],0.)]
    partial=[]
    expanded=0
    for _ in range(1,len(contours)):
        choices=[]
        for state in beams:
            for (a,b),group in groups.items():
                if (a in state.poses)==(b in state.poses):
                    continue
                anchor=a if a in state.poses else b
                new=b if anchor==a else a
                for c in group:
                    relative=transform(c.rotation,c.translation)
                    pose=state.poses[anchor]@(relative if anchor==a else invert(relative))
                    poly=apply(pose,contours[new])
                    overlaps=[overlap_fraction(poly,apply(p,contours[i])) for i,p in state.poses.items()]
                    expanded+=1
                    # Intermediate hypotheses are not accepted results; final checks remain at 5%.
                    if max(overlaps,default=0)>.35:
                        continue
                    edges=state.edges+[(a,b,relative)]
                    loops=0
                    for i,p in state.poses.items():
                        if i==anchor:continue
                        x,y=sorted((i,new)); group2=groups.get((x,y),[])
                        px=pose if x==new else p
                        py=pose if y==new else p
                        implied=invert(px)@py
                        near=[]
                        for candidate in group2:
                            t=transform(candidate.rotation,candidate.translation)
                            angle,distance=pose_error(implied,t,contours[y].mean(axis=0))
                            if angle<np.deg2rad(8) and distance<.012:
                                near.append((angle+distance*20,t))
                        if near:
                            loops+=1
                            edges.append((x,y,min(near,key=lambda z:z[0])[1]))
                    evidence = c.seam_support if ranker is None else 8 + 32*weights[id(c)]
                    choices.append(State(state.poses|{new:pose},edges,
                                         state.score+evidence+5*loops-10*sum(overlaps)))
        if not choices:break
        choices.sort(key=lambda x:x.score,reverse=True)
        beams=[]
        for candidate in choices:
            if any(set(candidate.poses)==set(prior.poses) and all(
                (lambda e:e[0]<np.deg2rad(5) and e[1]<.005)(
                    pose_error(candidate.poses[i],prior.poses[i],contours[i].mean(axis=0)))
                for i in candidate.poses) for prior in beams):
                continue
            beams.append(candidate)
            if len(beams)>=beam_width:break
        # Retain bounded alternatives that explicitly leave observations unmatched.
        partial.extend(beams[:2])
    accepted=[]
    refinements=[]
    pool = beams + [p for p in partial if len(p.poses) < len(contours)] if seam_aware else beams
    for state in pool:
        poses,info=optimize(state.poses,state.edges,contours)
        overlap=max((overlap_fraction(apply(poses[i],contours[i]),apply(poses[j],contours[j]))
                     for i in poses for j in poses if i<j),default=0.)
        info['max_overlap']=overlap
        info['coverage']=len(poses)
        refinements.append(info)
        conflict = seam_conflict(poses, state.edges, contours) if seam_aware else False
        info['seam_conflict'] = conflict
        if info.get('success') and overlap<=.05 and info['residual_rms_m']<=.004 and not conflict:
            accepted.append(State(poses,state.edges,state.score))
    # Avoid making a longer assembly win merely because it has more links.
    accepted.sort(key=lambda x:x.score/max(1,len(x.edges)) if seam_aware else x.score,reverse=True)
    counts.update(expanded=expanded,beam_width=beam_width,refinements=refinements,
                  accepted=len(accepted),status='ambiguous' if len(accepted)>1 else
                  ('unverified' if accepted else 'rejected'),
                  note='Experimental unmatched and seam checks enabled.' if seam_aware else
                  'Baseline: no seam ownership or distractor proof.')
    return accepted,counts
