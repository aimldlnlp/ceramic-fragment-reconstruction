"""Run the frozen geometry-based reconstruction on an RGB image and calibration."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ceramic.reconstruction import infer
from ceramic.seam_model import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path, help='RGB observation to reconstruct')
    parser.add_argument('--calibration', type=Path, default=ROOT/'outputs/calibration/calibration.json')
    parser.add_argument('--model', type=Path, default=ROOT/'outputs/compatibility_study/geometry_ablation.pt')
    args = parser.parse_args()
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f'cannot read image: {args.image}')
    homography = np.asarray(json.loads(args.calibration.read_text(encoding='utf8'))['H_image_to_plane'])
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = load_model(args.model)
    contours, states, info = infer(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), homography, model)
    output = {'status': info['status'], 'detected': len(contours), 'info': info,
              'poses': {str(i): pose.tolist() for i, pose in states[0].poses.items()} if states else {},
              'links': states[0].links if states else []}
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
