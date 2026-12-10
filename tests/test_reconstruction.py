import builtins
from pathlib import Path

import cv2
import numpy as np
import pytest

from ceramic.geometry import apply, transform
from ceramic.reconstruction import canonical, equivalent, infer
from ceramic.seam_model import load_model
from ceramic.seam_observation import Observation
from scripts.compatibility_supervision import OUT, annotations, context, observations


def translation(x,y):
    return transform(np.eye(2),np.array([x,y]))


def test_root_gauge_deduplicates_but_different_placements_do_not():
    first={2:np.eye(3),5:translation(.03,0.)}
    rotated=np.array([[0.,-1.,.2],[1.,0.,-.1],[0.,0.,1.]])
    second={i:rotated@p for i,p in first.items()}
    centers=[np.zeros(2) for _ in range(6)]
    assert equivalent(canonical(first),canonical(second),centers)
    second[5] = rotated@translation(.04,0.)
    assert not equivalent(canonical(first),canonical(second),centers)
    assert not equivalent(canonical(first),canonical({2:np.eye(3)}),centers)


def test_hybrid_validation_is_annotation_free(monkeypatch,tmp_path):
    if not (OUT/'geometry_ablation.pt').is_file():
        pytest.skip('trained geometry model is unavailable')
    import torch
    torch.set_num_threads(2)
    model=load_model(OUT/'geometry_ablation.pt')
    h,_=context()
    row=next(row for row in observations() if row['group']=='plate_pilot_17' and row['split']=='validation')
    rgb=cv2.cvtColor(cv2.imread(row['image']),cv2.COLOR_BGR2RGB)
    (tmp_path/'annotation.json').write_text('{"adjacency": [], "poses": [1234]}')
    monkeypatch.chdir(tmp_path)
    def forbidden(*args,**kwargs):
        raise AssertionError('Runtime attempted to read a file')
    for owner,name in ((builtins,'open'),(Path,'open'),(torch,'load'),(np,'load'),(cv2,'imread')):
        monkeypatch.setattr(owner,name,forbidden)
    contours,states,diagnostic=infer(rgb,h,model)
    assert len(contours)==6 and states
    assert diagnostic['status'] in {'partial','ambiguous'}
    for seam in diagnostic['observed_seams']:
        assert seam['bilateral_coverage']>=.64 and seam['rms_mm']<4
    _,empty,info=infer(np.zeros_like(rgb),h,model)
    assert not empty and info['status']=='rejected'


def test_distractor_rejected_without_losing_valid_fragments():
    if not (OUT/'geometry_ablation.pt').is_file():
        pytest.skip('trained geometry model is unavailable')
    import torch
    torch.set_num_threads(2)
    model=load_model(OUT/'geometry_ablation.pt')
    h,groups=context()
    row=next(row for row in observations() if row['group']=='plate_pilot_18' and row['split']=='validation')
    rgb=cv2.cvtColor(cv2.imread(row['image']),cv2.COLOR_BGR2RGB)
    _,states,info=infer(rgb,h,model)
    identities,_=annotations(row,Observation(rgb,h),groups)
    observed_valid={i for i,(asset,_,_) in identities.items() if asset==row['group']}
    assert len(observed_valid)==4
    assert info['status']=='partial' and set(states[0].poses)==observed_valid


def test_completion_recovers_case14_without_using_annotations(monkeypatch,tmp_path):
    if not (OUT/'geometry_ablation.pt').is_file():
        pytest.skip('trained geometry model is unavailable')
    import torch
    from scripts.evaluate_compatibility import measure

    torch.set_num_threads(2)
    model=load_model(OUT/'geometry_ablation.pt')
    h,groups=context()
    row=next(row for row in observations() if row['group']=='plate_pilot_14' and row['split']=='validation')
    rgb=cv2.cvtColor(cv2.imread(row['image']),cv2.COLOR_BGR2RGB)
    (tmp_path/'annotation.json').write_text('{"poses":[999],"adjacency":[[0,0]]}')

    def forbidden(*args,**kwargs):
        raise AssertionError('Completion attempted to read oracle data')

    with monkeypatch.context() as isolated:
        isolated.chdir(tmp_path)
        for owner,name in ((builtins,'open'),(Path,'open'),(torch,'load'),(np,'load'),(cv2,'imread')):
            isolated.setattr(owner,name,forbidden)
        contours,states,info=infer(rgb,h,model)
    assert len(contours)==7 and info['status']=='partial'
    assert any(trial['accepted'] for trial in info['completion'])
    assert any(not trial['accepted'] and trial['attachment'] for trial in info['completion'])
    ids,refs=annotations(row,Observation(rgb,h),groups)
    metrics=measure(states[0].poses,contours,ids,refs,row)
    assert metrics['valid_selected']==6 and metrics['foreign_selected']==0
    assert metrics['centroid_mm']<=6 and metrics['rotation_deg']<=6
    assert metrics['max_overlap']<=.05 and metrics['seam_rms_mm']<=5
