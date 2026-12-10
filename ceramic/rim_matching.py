"""Generate bounded pairwise rotations from image-estimated circular rims."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from ceramic.matching import overlap_fraction, resample
from ceramic.rim import select_rims


@dataclass(frozen=True)
class Hypothesis:
    first: int
    second: int
    angle: float
    rotation: np.ndarray
    translation: np.ndarray
    seam_support: int
    overlap: float


def generate(contours: list[np.ndarray], top_k: int = 5) -> tuple[list[Hypothesis], dict]:
    """Find proper planar poses using only contours and an estimated shared rim radius."""
    if not 1 <= top_k <= 5:
        raise ValueError('top_k must be within the frozen budget 1..5')
    rims = select_rims(contours)
    curves = [resample(c,.002) for c in contours]
    # A soft thickness band suppresses shared outer circular rim, not a source ID.
    edges = [curve[np.abs(np.linalg.norm(curve-rim.center,axis=1)-rim.radius) > .004]
             for curve,rim in zip(curves,rims)]
    raw_count, plausible, output = 0, 0, []
    for i in range(len(contours)):
        if len(edges[i]) < 8:
            continue
        tree = cKDTree(edges[i])
        for j in range(i+1,len(contours)):
            if len(edges[j]) < 8:
                continue
            candidates = []
            for deg in range(0,360,3):
                theta = np.deg2rad(deg)
                r = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
                t = rims[i].center-r@rims[j].center
                points = edges[j]@r.T+t
                distances, _ = tree.query(points)
                support = int(np.count_nonzero(distances < .004))
                raw_count += 1
                if support < 8:
                    continue
                overlap = overlap_fraction(contours[i],contours[j]@r.T+t)
                if overlap > .035:
                    continue
                plausible += 1
                candidates.append(Hypothesis(i,j,float(theta),r,t,support,overlap))
            candidates.sort(key=lambda x:(-x.seam_support,x.overlap))
            selected = []
            for c in candidates:
                if all(abs((c.angle-v.angle+np.pi)%(2*np.pi)-np.pi) >= np.deg2rad(9) for v in selected):
                    selected.append(c)
                if len(selected) == top_k:
                    break
            output.extend(selected)
    return output, dict(raw_rotations=raw_count, after_pruning=plausible,
                        retained=len(output), top_k=top_k,
                        rim_radii_mm=[float(a.radius*1000) for a in rims])
