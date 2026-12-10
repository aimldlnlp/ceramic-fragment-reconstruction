import numpy as np
import pytest
from ceramic.geometry import apply, invert, pose_error, transform


def rot(angle):
    return np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])


def test_se2_inverse_composition_and_point_error():
    first = transform(rot(.7), np.array([.12,-.08]))
    second = transform(rot(-.2), np.array([-.04,.09]))
    points = np.array([[.02,.01],[-.02,.04]])
    np.testing.assert_allclose(apply(first@second,points),apply(first,apply(second,points)))
    np.testing.assert_allclose(apply(invert(first),apply(first,points)),points,atol=1e-12)
    np.testing.assert_allclose(pose_error(first,first,points[0]),(0.,0.),atol=1e-14)


def test_reflection_and_invalid_homogeneous_transform_rejected():
    with pytest.raises(ValueError):
        transform(np.diag([1.,-1.]),np.zeros(2))
    invalid = np.eye(3)
    invalid[2,0] = 1
    with pytest.raises(ValueError):
        invert(invalid)


def test_origin_change_preserves_pointwise_error():
    prediction = transform(rot(.05),np.array([.01,.02]))
    reference = transform(rot(0),np.array([.011,.018]))
    point = np.array([.1,-.08])
    change = transform(rot(0), np.array([10.,-12.]))
    adjusted_prediction = prediction@invert(change)
    adjusted_reference = reference@invert(change)
    np.testing.assert_allclose(pose_error(prediction,reference,point),
        pose_error(adjusted_prediction,adjusted_reference,apply(change,point)),atol=1e-12)
