"""Compare hybrid development runs without reading any independent final group."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import psutil
import torch

from ceramic.reconstruction import infer
from ceramic.seam_model import load_model
from ceramic.seam_observation import Observation
from scripts.evaluate_compatibility import measure
from scripts.compatibility_supervision import OUT,context,observations,annotations,write


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('tag',choices=['iteration1','iteration2','ablation','targeted1','targeted2','targeted_ablation'])
    args=cli.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    h,groups=context()
    model=load_model(OUT/'geometry_ablation.pt')
    target_name={'targeted2': 'refined', 'targeted_ablation': 'score_ablation'}.get(args.tag, args.tag)
    target=Path('outputs/reconstruction_evaluation' if args.tag.startswith('targeted') else 'outputs/reconstruction_reference')/target_name
    target.mkdir(exist_ok=False)
    for row in observations():
        if row['split']!='validation':
            continue
        image=cv2.cvtColor(cv2.imread(row['image']),cv2.COLOR_BGR2RGB)
        start=time.perf_counter()
        contours,states,info=infer(image,h,model,learned=not args.tag.endswith('ablation'))
        seconds=time.perf_counter()-start
        memory=psutil.Process().memory_info()
        ids,refs=annotations(row,Observation(image,h),groups)
        poses=states[0].poses if states else {}
        report=dict(group=row['group'],case=row['case'],image=row['image'],status=info['status'],info=info,
                    seconds=seconds,peak_bytes=getattr(memory,'peak_wset',memory.rss),
                    metrics=measure(poses,contours,ids,refs,row),links=states[0].links if states else [],
                    poses={str(i):p.tolist() for i,p in poses.items()},
                    alternatives=[{str(i):p.tolist() for i,p in state.poses.items()} for state in states])
        write(target/f'{row["group"]}.json',report)
        print(row['group'],info['status'],report['metrics'],flush=True)


if __name__=='__main__':
    main()
