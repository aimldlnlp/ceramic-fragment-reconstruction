import builtins
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from ceramic.pipeline import infer
from ceramic.rim_matching import Hypothesis
from ceramic.seam_model import load_model
from scripts.compatibility_supervision import label


def test_label_requires_correspondence_and_pose():
    from types import SimpleNamespace

    points = np.c_[np.linspace(0,.03,16), np.zeros(16)]
    obs = SimpleNamespace(contours=[points,points])
    candidate = Hypothesis(0,1,0.,np.eye(2),np.zeros(2),16,0.)
    labels = {0:('a',0,np.eye(3)),1:('a',1,np.eye(3))}
    groups = {'a':{'symmetric':False}}
    references = {(0,1):points}
    assert label(candidate,(points,points),obs,labels,references,groups)==(1,'verified_seam')
    assert label(candidate,(points,points+.02),obs,labels,references,groups)==(0,'wrong_boundary')
    wrong = Hypothesis(0,1,0.,np.eye(2),np.array([.01,0]),16,0.)
    assert label(wrong,(points,points),obs,labels,references,groups)==(0,'wrong_pose')
    assert label(candidate,(points,points),obs,labels,references,{'a':{'symmetric':True}})[0]==-1


def test_trained_runtime_uses_rgb_and_calibration_only(monkeypatch,tmp_path):
    root = Path('outputs/compatibility_study')
    path = root/'appearance.pt'
    if not path.exists():
        pytest.skip('trained pilot artifacts are local')
    model = load_model(path)
    torch.set_num_threads(2)
    h = np.array(json.loads(Path('outputs/calibration/calibration.json').read_text())['H_image_to_plane'])
    raw = cv2.imread(str(root/'rgb/train/plate_pilot_00.png'))
    assert raw is not None
    rgb = cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)
    expected = infer(rgb,h,beam_width=2,seam_model=model)
    (tmp_path/'annotations.json').write_text(json.dumps({'artifact':'wrong','adjacency':[[0,0]]}))
    monkeypatch.chdir(tmp_path)
    def forbidden(*args,**kwargs):
        raise AssertionError('Inference attempted to open hidden files')
    for owner,key in ((builtins,'open'),(Path,'open'),(np,'load'),(cv2,'imread'),(torch,'load')):
        monkeypatch.setattr(owner,key,forbidden)
    result = infer(rgb,h,beam_width=2,seam_model=model)
    assert expected[2]['retained'] > 0
    assert expected[2]['status']==result[2]['status']
    assert expected[1] and len(expected[1])==len(result[1])
    for a,b in zip(expected[1],result[1]):
        assert a.links==b.links and a.poses.keys()==b.poses.keys()
        for i in a.poses:
            np.testing.assert_allclose(a.poses[i],b.poses[i],rtol=0,atol=1e-12)
