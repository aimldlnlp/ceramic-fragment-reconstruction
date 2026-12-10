"""Bounded sub-contour matching and simple conflict-aware assembly."""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class Candidate:
    first: int
    second: int
    error_m: float
    length_m: float
    rotation: np.ndarray
    translation: np.ndarray


def resample(points: np.ndarray, spacing: float = .002) -> np.ndarray:
    """Resample a closed curve approximately uniformly by arc length."""
    points = np.asarray(points, dtype=float)
    if len(points) < 3 or not np.isfinite(points).all():
        raise ValueError('Expected a finite polygon with at least three points')
    closed = np.vstack((points, points[0]))
    distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    if distances[-1] < .01:
        raise ValueError('Degenerate contour')
    t = np.linspace(0, distances[-1], max(6, round(distances[-1]/spacing)), endpoint=False)
    return np.column_stack([np.interp(t, distances, closed[:, axis]) for axis in range(2)])


def rigid(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Least-squares proper 2D rigid transform mapping source to target."""
    a, b = source.mean(axis=0), target.mean(axis=0)
    x, y = source-a, target-b
    c = float(np.sum(x[:, 0]*y[:, 0]+x[:, 1]*y[:, 1]))
    s = float(np.sum(x[:, 0]*y[:, 1]-x[:, 1]*y[:, 0]))
    theta = np.arctan2(s, c)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    trans = b-rot@a
    error = float(np.sqrt(np.mean(np.sum((source@rot.T+trans-target)**2, axis=1))))
    return rot, trans, error


def candidates(contours: list[np.ndarray]) -> list[Candidate]:
    """Propose one best locally compatible boundary per unordered piece pair."""
    curves = [resample(c) for c in contours]
    found = []
    for i in range(len(curves)):
        for j in range(i+1, len(curves)):
            a, b = curves[i], curves[j]
            best = None
            # Avoid very short coincidental matches and reject overlap during selection.
            for n in (40, 48):
                if min(len(a), len(b)) <= n:
                    continue
                for ia in range(0, len(a), 3):
                    aa = a[(ia+np.arange(n)) % len(a)]
                    for ib in range(0, len(b), 3):
                        bb = b[(ib+np.arange(n)) % len(b)][::-1]
                        rot, trans, err = rigid(bb, aa)
                        if err <= .0015 and (best is None or err < best.error_m):
                            moved = contours[j]@rot.T+trans
                            if overlap_fraction(contours[i], moved) <= .03:
                                best = Candidate(i, j, err, n*.002, rot, trans)
            if best is not None:
                found.append(best)
    return sorted(found, key=lambda c: c.error_m)


def overlap_fraction(first: np.ndarray, second: np.ndarray) -> float:
    """Estimate intersection area relative to the smaller contour on a 1 mm grid."""
    both = np.vstack((first, second))
    origin = both.min(axis=0)-.003
    shape = np.ceil((both.max(axis=0)-origin)/.001).astype(int)+4
    if np.any(shape > 1000):
        return 1.
    masks = []
    for poly in (first, second):
        canvas = np.zeros((shape[1], shape[0]), np.uint8)
        cv2.fillPoly(canvas, [np.round((poly-origin)/.001).astype(np.int32)], 1)
        masks.append(canvas)
    return float(np.count_nonzero(masks[0] & masks[1]) / max(1, min(np.sum(masks[0]), np.sum(masks[1]))))


def pair_is_acceptable(candidate: Candidate, contours: list[np.ndarray], max_error_m=.0015,
                       max_overlap=.03) -> bool:
    """Reject poor local fit and configurations with overlapping interiors."""
    moved = contours[candidate.second]@candidate.rotation.T + candidate.translation
    return candidate.error_m <= max_error_m and overlap_fraction(contours[candidate.first], moved) <= max_overlap
