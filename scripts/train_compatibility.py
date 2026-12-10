"""Train on source-disjoint pilot groups and freeze selection before testing."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from ceramic.seam_model import SeamModel,probabilities
from scripts.compatibility_supervision import OUT,context,extract,observations,write


def pr(scores,labels,threshold=.5):
    mask = labels>=0
    y = labels[mask]
    s = scores[mask]
    order = np.argsort(-s,kind='stable')
    yy = y[order]
    # AP at distinct score boundaries, so tied classical scores don't gain from input order.
    ends = np.flatnonzero(np.r_[np.diff(s[order])!=0,True]) if len(s) else np.array([],int)
    hits = np.cumsum(yy)[ends]
    positives = int(y.sum())
    ap = float(np.sum(np.diff(np.r_[0,hits])*hits/(ends+1))/positives) if positives else None
    positive = s>=threshold
    tp = int(y[positive].sum())
    return dict(ap=ap,precision=tp/max(1,int(positive.sum())),recall=tp/max(1,positives),
                positives=positives,n=len(y),tp=tp,fp=int(positive.sum())-tp)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--geometry-only',action='store_true')
    args = cli.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(2026)
    stem = 'geometry_ablation' if args.geometry_only else 'appearance'
    path = OUT/f'{stem}.pt'
    if path.exists():
        raise FileExistsError(path)
    h,groups = context()
    start = time.perf_counter()
    splits = {}
    counts = {}
    for split in ('train','validation'):
        items = []
        for row in observations():
            if row['split'] == split:
                assert all(groups[g]['split']==split for g in row['sources'])
                _,_,p,g,labels,_,_ = extract(row,h,groups)
                items.append((p,g,np.array([y for y,_ in labels]),[reason for _,reason in labels]))
        splits[split] = tuple(np.concatenate([item[k] for item in items]) for k in range(3))
        counts[split] = dict(Counter(reason for item in items for reason in item[3]))
    train_time = time.perf_counter()
    patches,geometry,labels = splits['train']
    valid = labels>=0
    pp,gg,yy = (torch.from_numpy(a[valid]) for a in (patches,geometry,labels.astype(np.float32)))
    if not 0 < yy.sum() < len(yy) or not np.any(splits['validation'][2]==1):
        raise RuntimeError('Both label classes and validation positives are required')
    pos_weight = (len(yy)-yy.sum())/yy.sum()
    model = SeamModel(not args.geometry_only)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002)
    log = []
    best = -1.
    for epoch in range(1,11):
        model.train()
        losses = []
        for ids in torch.randperm(len(yy)).split(64):
            optimizer.zero_grad()
            loss = loss_fn(model(pp[ids],gg[ids]),yy[ids])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        val = pr(probabilities(model,*splits['validation'][:2]),splits['validation'][2])
        log.append(dict(epoch=epoch,loss=float(np.mean(losses)),validation=val))
        if val['ap'] > best+1e-5:
            best,best_epoch = val['ap'],epoch
            weights = {key:value.detach().clone() for key,value in model.state_dict().items()}
        if epoch-best_epoch >= 3:
            break
    model.load_state_dict(weights)
    scores = probabilities(model,*splits['validation'][:2])
    targets = splits['validation'][2]
    thresholds = [.25,.35,.45,.5,.55,.65,.75]
    def f1(threshold):
        row=pr(scores,targets,threshold)
        return 2*row['precision']*row['recall']/max(1e-9,row['precision']+row['recall'])
    threshold = max(thresholds,key=f1)
    with path.open('xb') as stream:
        torch.save(dict(weights=weights,appearance=model.appearance),stream)
    result = dict(device='cpu',torch=torch.__version__,threads=2,seed=2026,parameters=sum(p.numel() for p in model.parameters()),
                  counts=counts,epochs=log,best_epoch=best_epoch,threshold=threshold,
                  validation=pr(scores,targets,threshold),preprocessing_seconds=train_time-start,
                  training_seconds=time.perf_counter()-train_time)
    write(OUT/f'{stem}_training.json',result)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
