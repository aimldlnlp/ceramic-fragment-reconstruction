"""Small PyTorch CPU compatibility model with no annotation dependencies."""
from pathlib import Path

import numpy as np
import torch
from torch import nn


class SeamModel(nn.Module):
    def __init__(self, appearance=True):
        super().__init__()
        self.appearance = appearance
        if appearance:
            self.image = nn.Sequential(nn.Conv2d(8,12,3,padding=1),nn.ReLU(),
                                       nn.AvgPool2d((2,4)),nn.Conv2d(12,12,3,padding=1),
                                       nn.ReLU(),nn.AdaptiveAvgPool2d((1,4)),nn.Flatten())
        self.head = nn.Sequential(nn.Linear(53 if appearance else 5,24),nn.ReLU(),nn.Linear(24,1))

    def forward(self, patch, geometry):
        values = torch.cat((self.image(patch),geometry),1) if self.appearance else geometry
        return self.head(values).squeeze(1)


def load_model(path: Path):
    state = torch.load(path,map_location='cpu',weights_only=True)
    model = SeamModel(state['appearance'])
    model.load_state_dict(state['weights'])
    return model.eval()


def probabilities(model, patches, geometry):
    if not len(geometry):
        return np.empty(0)
    with torch.inference_mode():
        return model(torch.from_numpy(patches),torch.from_numpy(geometry)).sigmoid().numpy()
