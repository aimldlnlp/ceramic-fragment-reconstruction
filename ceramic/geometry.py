"""Proper planar transforms, with explicit source-to-target conventions."""
import numpy as np


def transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Build T_target_from_source, rejecting scale, shear and reflection."""
    r = np.asarray(rotation, dtype=float)
    t = np.asarray(translation, dtype=float)
    if r.shape != (2, 2) or t.shape != (2,) or not np.isfinite(r).all() or not np.isfinite(t).all():
        raise ValueError('Expected finite 2D rotation and translation')
    if not np.allclose(r.T@r, np.eye(2), atol=1e-8) or not np.isclose(np.linalg.det(r), 1., atol=1e-8):
        raise ValueError('Expected a proper rotation')
    result = np.eye(3)
    result[:2,:2], result[:2,2] = r, t
    return result


def invert(value: np.ndarray) -> np.ndarray:
    """Invert a proper SE(2) transform."""
    checked = transform(value[:2,:2], value[:2,2])
    if not np.allclose(value, checked, atol=1e-8):
        raise ValueError('Expected a homogeneous SE(2) transform')
    r = checked[:2,:2].T
    return transform(r, -r@checked[:2,2])


def apply(value: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Map row-vector points from source to target coordinates."""
    return np.asarray(points)@value[:2,:2].T + value[:2,2]


def pose_error(predicted: np.ndarray, reference: np.ndarray, point: np.ndarray) -> tuple[float, float]:
    """Return wrapped angular error in radians and displacement at a source point in metres."""
    delta = predicted[:2,:2]@reference[:2,:2].T
    angle = abs(float(np.arctan2(delta[1,0], delta[0,0])))
    distance = float(np.linalg.norm(apply(predicted, point)-apply(reference, point)))
    return angle, distance
