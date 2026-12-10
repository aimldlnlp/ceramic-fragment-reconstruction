import numpy as np
from ceramic.geometry import apply, invert, transform
from ceramic.pose_graph import optimize


def test_joint_refinement_reduces_cycle_error():
    def pose(theta,x,y):
        return transform(np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]]),np.array([x,y]))
    truth={0:pose(0,0,0),1:pose(.3,.1,.04),2:pose(-.2,.04,.1)}
    contours=[np.array([[0.,0.],[.01,0.],[0.,.01]]) for _ in range(3)]
    edges=[(i,j,invert(truth[i])@truth[j]) for i,j in ((0,1),(1,2),(0,2))]
    initial={0:truth[0],1:pose(.32,.103,.04),2:pose(-.22,.038,.098)}
    result,info=optimize(initial,edges,contours)
    assert info['success'] and info['nfev'] <= 60
    for i in truth:
        np.testing.assert_allclose(apply(result[i],contours[i]),apply(truth[i],contours[i]),atol=1e-5)
