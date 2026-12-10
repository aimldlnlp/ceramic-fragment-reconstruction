"""Focused tests of observable image and geometric primitives."""
import numpy as np
import pytest
from ceramic.matching import overlap_fraction, resample, rigid
from ceramic.perception import segment, to_plane


def test_rigid_transform_and_no_reflection():
    points = np.array([[0., 0.], [.02, 0.], [.03, .01], [.04, -.01]])
    angle = .7
    expected = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    target = points@expected.T + [.12, -.03]
    rotation, translation, error = rigid(points, target)
    np.testing.assert_allclose(rotation, expected, atol=1e-12)
    np.testing.assert_allclose(translation, [.12, -.03], atol=1e-12)
    assert error < 1e-12 and np.linalg.det(rotation) > 0


def test_overlap_and_degenerate_contour():
    square = np.array([[0., 0.], [.02, 0.], [.02, .02], [0., .02]])
    assert overlap_fraction(square, square) == 1
    assert overlap_fraction(square, square+[.04, 0]) == 0
    with pytest.raises(ValueError):
        resample(np.zeros((4, 2)))


def test_empty_invalid_rgb_and_identity_calibration():
    assert segment(np.zeros((80, 80, 3), dtype=np.uint8)) == []
    with pytest.raises(ValueError):
        segment(np.zeros((80, 80), dtype=np.uint8))
    points = np.array([[1., 2.], [4., 5.], [7., 8.]])
    np.testing.assert_allclose(to_plane(points, np.eye(3)), points)
