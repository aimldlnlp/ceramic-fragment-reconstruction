"""Estimate plausible circular rim arcs directly from observed contours."""
from dataclasses import dataclass
import numpy as np
from ceramic.matching import resample


@dataclass(frozen=True)
class Arc:
    center: np.ndarray
    radius: float
    residual: float
    indices: np.ndarray
    samples: np.ndarray


def arc_hypotheses(contour: np.ndarray) -> list[Arc]:
    """Return plausible image-derived arcs; radius range is a broad plate-class prior."""
    points = resample(contour, .002)
    arcs = []
    for n in (16, 24, 32, 40):
        if n >= len(points):
            continue
        for start in range(0, len(points), 2):
            ids = (start+np.arange(n)) % len(points)
            xy = points[ids]
            # Centre coordinates locally for a more stable circle fit.
            mean = xy.mean(axis=0)
            x = xy-mean
            matrix = np.column_stack((2*x[:,0],2*x[:,1],np.ones(n)))
            result, _, rank, _ = np.linalg.lstsq(matrix, np.sum(x*x,axis=1), rcond=None)
            if rank != 3:
                continue
            center = result[:2]+mean
            d = np.linalg.norm(xy-center, axis=1)
            radius = float(d.mean())
            error = float(np.sqrt(np.mean((d-radius)**2)))
            if .04 <= radius <= .25 and error <= .0015:
                arcs.append(Arc(center,radius,error,ids,points))
    return arcs


def select_rims(contours: list[np.ndarray]) -> list[Arc]:
    """Choose common-radius arc hypotheses without inspecting source geometry."""
    choices = [arc_hypotheses(contour) for contour in contours]
    if any(not group for group in choices):
        raise ValueError('Insufficient circular-rim evidence')
    # Hypothesize radius from observations; prefer longer arcs with good fit.
    radii = np.arange(.04,.251,.002)
    best_score, best = float('inf'), None
    for radius in radii:
        picked = [min(group, key=lambda a: a.residual + .20*abs(a.radius-radius) + .02/len(a.indices))
                  for group in choices]
        score = sum(a.residual + .20*abs(a.radius-radius) + .02/len(a.indices) for a in picked)
        if score < best_score:
            best_score, best = score, picked
    return best
