"""Small, bounded beam search over observed-fragment pose hypotheses."""
from dataclasses import dataclass
import numpy as np
from ceramic.geometry import apply, invert, pose_error, transform
from ceramic.matching import overlap_fraction
from ceramic.rim_matching import generate


@dataclass
class Assembly:
    poses: dict[int, np.ndarray]
    score: float
    links: list[tuple[int,int]]


def solve(contours: list[np.ndarray], beam_width: int = 16) -> tuple[list[Assembly], dict]:
    """Return ranked pose hypotheses; all inputs are observation-derived contours."""
    if not contours:
        return [], {'status':'rejected', 'reason':'no fragments'}
    hypotheses, counts = generate(contours)
    grouped = {}
    for h in hypotheses:
        grouped.setdefault((h.first,h.second),[]).append(h)
    beams = [Assembly({0:np.eye(3)},0.,[])]
    expanded = 0
    for _ in range(1,len(contours)):
        next_beams = []
        for state in beams:
            for (first,second), group in grouped.items():
                if (first in state.poses) == (second in state.poses):
                    continue
                anchor = first if first in state.poses else second
                new = second if anchor == first else first
                for h in group:
                    relative = transform(h.rotation,h.translation)
                    base = state.poses[anchor]@(relative if anchor == first else invert(relative))
                    # Recover small observation-centre errors without weakening overlap limits.
                    existing_centers = [apply(other_pose,contours[i]).mean(axis=0)
                                        for i,other_pose in state.poses.items()]
                    direction = apply(base,contours[new]).mean(axis=0)-np.mean(existing_centers,axis=0)
                    norm = np.linalg.norm(direction)
                    direction = direction/norm if norm > 1e-12 else np.zeros(2)
                    pose, overlaps = None, None
                    for offset in (0.,.002,.004,.006):
                        trial = base.copy()
                        trial[:2,2] += offset*direction
                        poly = apply(trial,contours[new])
                        trial_overlap = [overlap_fraction(poly,apply(other_pose,contours[i]))
                                         for i,other_pose in state.poses.items()]
                        expanded += 1
                        if max(trial_overlap,default=0) <= .05:
                            pose, overlaps = trial, trial_overlap
                            break
                    if pose is None:
                        continue
                    # Check additional pair edges when both fragments are present.
                    support = 0
                    for i,other_pose in state.poses.items():
                        if i == anchor:
                            continue
                        a,b = sorted((i,new))
                        group2 = grouped.get((a,b),[])
                        if not group2:
                            continue
                        pose_a = pose if a == new else other_pose
                        pose_b = pose if b == new else other_pose
                        implied = invert(pose_a)@pose_b
                        for candidate in group2:
                            reference = transform(candidate.rotation,candidate.translation)
                            angle, displacement = pose_error(implied,reference,contours[b].mean(axis=0))
                            if angle < np.deg2rad(8) and displacement < .008:
                                support += 1
                                break
                    new_poses = state.poses | {new:pose}
                    score = state.score+h.seam_support+5*support-10*sum(overlaps)
                    next_beams.append(Assembly(new_poses,score,state.links+[(anchor,new)]))
        if not next_beams:
            break
        next_beams.sort(key=lambda state:state.score,reverse=True)
        # Suppress equivalent placements to reserve beam capacity for alternatives.
        beams = []
        for candidate in next_beams:
            duplicate = False
            for prior in beams:
                if set(candidate.poses) != set(prior.poses):
                    continue
                errors = [pose_error(candidate.poses[i],prior.poses[i],contours[i].mean(axis=0))
                          for i in candidate.poses]
                if all(a < np.deg2rad(5) and d < .005 for a,d in errors):
                    duplicate = True
                    break
            if not duplicate:
                beams.append(candidate)
            if len(beams) == beam_width:
                break
    largest = max(len(x.poses) for x in beams)
    # Without a reliable completeness prior, using all detections is not proof of completeness.
    status = 'partial' if largest < len(contours) else ('ambiguous' if len(beams)>1 else 'assembled_observed')
    counts.update(expanded=expanded, retained_assemblies=len(beams),
                  largest_component=largest,status=status)
    return beams, counts
