import builtins
from pathlib import Path
import cv2
import numpy as np
import pytest
from ceramic.assembly import solve
from ceramic.global_assembly import solve_global
from ceramic.pipeline import infer
from ceramic.perception import segment_ceramic


def test_runtime_requires_no_ground_truth_files(monkeypatch):
    image_path = Path('outputs/segmentation/development/11_rgb.png')
    if not image_path.exists():
        pytest.skip('development observation not present')
    rgb = cv2.cvtColor(cv2.imread(str(image_path)),cv2.COLOR_BGR2RGB)
    # Approximate pixel scale is enough for this API-isolation check.
    contours=[c*.00115 for c in segment_ceramic(rgb)]
    def forbidden(*args,**kwargs):
        raise AssertionError('Runtime attempted to read hidden data')
    monkeypatch.setattr(builtins,'open',forbidden)
    monkeypatch.setattr(np,'load',forbidden)
    hypotheses, report=solve(contours,beam_width=2)
    assert hypotheses and report['largest_component'] >= 2


def test_empty_observation_is_rejected():
    assemblies, report = solve([])
    assert assemblies == [] and report['status'] == 'rejected'


def test_global_solver_does_not_read_oracle_files(monkeypatch):
    image_path=Path('outputs/segmentation/development/11_rgb.png')
    if not image_path.exists():
        pytest.skip('development observation not present')
    rgb=cv2.cvtColor(cv2.imread(str(image_path)),cv2.COLOR_BGR2RGB)
    h=np.diag([.00115,.00115,1.])
    def forbidden(*args,**kwargs):
        raise AssertionError('Runtime attempted to read ground-truth files')
    monkeypatch.setattr(builtins,'open',forbidden)
    monkeypatch.setattr(np,'load',forbidden)
    monkeypatch.setattr(cv2,'imread',forbidden)
    contours,states,report=infer(rgb,h,beam_width=2)
    assert len(contours)==6
    assert report['status'] in ('rejected','unverified','ambiguous')
    assert isinstance(states,list)
    monkeypatch.setenv('CERAMIC_FRAGMENT_ID', 'randomized-hidden-id')
    other_contours,other_states,other_report=infer(rgb,h,beam_width=2)
    assert report['status'] == other_report['status']
    for first, second in zip(contours, other_contours):
        np.testing.assert_array_equal(first, second)
    assert len(states) == len(other_states)
    for first, second in zip(states, other_states):
        assert first.poses.keys() == second.poses.keys()
        for key in first.poses:
            np.testing.assert_allclose(first.poses[key], second.poses[key], atol=1e-12)
