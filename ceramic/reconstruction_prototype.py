"""Experimental confidence-weighted selection using observed candidate loops."""
import numpy as np

from ceramic.geometry import apply, invert, pose_error, transform
from ceramic.global_assembly import State
from ceramic.matching import overlap_fraction
from ceramic.pose_graph import optimize
from ceramic.rim_matching import generate
from ceramic.seam_model import probabilities
from ceramic.seam_observation import Observation


def infer(rgb, homography, model, *, trace=None):
    """Return bounded observational hypotheses without reading any annotations."""
    obs = Observation(rgb, homography)
    contours = obs.contours
    if not contours:
        return contours, [], {'status': 'rejected', 'reason': 'no observations'}
    candidates, counts = generate(contours)
    evidence = [obs.evidence(c) for c in candidates]
    if not evidence:
        return contours, [], {'status': 'rejected', 'reason': 'no candidates'}
    scores = probabilities(model, np.stack([e[0] for e in evidence]),
                           np.stack([e[1] for e in evidence]))
    groups = {}
    for candidate, score in zip(candidates, scores):
        if score >= .55:
            groups.setdefault((candidate.first, candidate.second), []).append((candidate, float(score)))
    # The top two candidates per pair represent distinct local alternatives.
    groups = {pair: sorted(items, key=lambda item: item[1], reverse=True)[:2]
              for pair, items in groups.items()}
    beams = [State({root: np.eye(3)}, [], 0.) for root in range(len(contours))]
    final = []
    for depth in range(1, len(contours)):
        options = []
        for state in beams:
            for (a, b), candidates_for_pair in groups.items():
                if (a in state.poses) == (b in state.poses):
                    continue
                anchor = a if a in state.poses else b
                new = b if anchor == a else a
                for candidate, score in candidates_for_pair:
                    relative = transform(candidate.rotation, candidate.translation)
                    pose = state.poses[anchor] @ (relative if anchor == a else invert(relative))
                    poly = apply(pose, contours[new])
                    overlaps = [overlap_fraction(poly, apply(p, contours[i])) for i, p in state.poses.items()]
                    if max(overlaps, default=0.) > .35:
                        continue
                    edges = state.edges + [(a, b, relative)]
                    support = []
                    for previous, previous_pose in state.poses.items():
                        if previous == anchor:
                            continue
                        i, j = sorted((previous, new))
                        pi = pose if i == new else previous_pose
                        pj = pose if j == new else previous_pose
                        implied = invert(pi) @ pj
                        matches = []
                        for edge, confidence in groups.get((i, j), []):
                            value = transform(edge.rotation, edge.translation)
                            angle, distance = pose_error(implied, value, contours[j].mean(axis=0))
                            if angle < np.deg2rad(8) and distance < .012:
                                matches.append((confidence, value))
                        if matches:
                            confidence, value = max(matches, key=lambda x: x[0])
                            support.append(confidence)
                            edges.append((i, j, value))
                    value = state.score + (score-.55) + sum(x-.55 for x in support) - sum(overlaps)
                    options.append(State(state.poses | {new: pose}, edges, value))
        if not options:
            break
        options.sort(key=lambda s: s.score, reverse=True)
        beams = []
        for state in options:
            if any(set(state.poses) == set(old.poses) and all(
                pose_error(state.poses[i], old.poses[i], contours[i].mean(axis=0))[0] < np.deg2rad(5)
                and pose_error(state.poses[i], old.poses[i], contours[i].mean(axis=0))[1] < .005
                for i in state.poses) for old in beams):
                continue
            beams.append(state)
            if len(beams) == 16:
                break
        final.extend(beams[:2])
        if trace is not None:
            trace(depth, options, beams)
    accepted = []
    for state in beams + [s for s in final if len(s.poses) < len(contours)]:
        poses, info = optimize(state.poses, state.edges, contours)
        overlap = max((overlap_fraction(apply(poses[i], contours[i]), apply(poses[j], contours[j]))
                      for i in poses for j in poses if i < j), default=0.)
        if trace is not None:
            trace('refinement', state, (poses, info, overlap))
        if not info['success'] or overlap > .05 or info['residual_rms_m'] > .004:
            continue
        actual = []
        for a, b, _ in state.edges:
            first, second = apply(poses[a], obs.curves[a]), apply(poses[b], obs.curves[b])
            from scipy.spatial import cKDTree
            d, _ = cKDTree(first).query(second)
            actual.append(int(np.sum(d < .004)))
        if actual and min(actual) >= 8:
            accepted.append(State(poses, state.edges, state.score))
    accepted.sort(key=lambda state: state.score, reverse=True)
    counts.update(status='ambiguous' if len(accepted) > 1 else 'unverified' if accepted else 'rejected',
                  accepted=len(accepted), confidence_cutoff=.55,
                  note='Prototype score and confidence are not calibrated')
    return contours, accepted, counts
