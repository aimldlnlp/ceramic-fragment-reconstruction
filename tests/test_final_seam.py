import numpy as np
from ceramic.global_assembly import seam_conflict, solve_global


def test_seam_ownership_detects_reused_boundary():
    line = np.c_[np.linspace(0,.03,20), np.zeros(20)]
    contours = [line, line.copy(), line.copy()]
    poses = {i: np.eye(3) for i in range(3)}
    edges = [(0,1,np.eye(3)), (0,2,np.eye(3))]
    assert seam_conflict(poses, edges, contours)
    assert not seam_conflict(poses, edges[:1], contours)


def test_empty_input_is_rejected():
    states, info = solve_global([])
    assert states == [] and info['status'] == 'rejected'
