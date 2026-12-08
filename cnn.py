import torch
from torch import nn


class SoundCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 1)),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 1)),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(64, 10)

    def forward(self, x, valid_frames):
        # All three blocks preserve the time dimension and use the same time mask.
        time = torch.arange(x.size(-1), device=x.device)
        mask = (time < valid_frames[:, None])[:, None, None, :]
        x = self.block1(x * mask)
        x = self.block2(x * mask)
        x = self.block3(x * mask)
        # Average over frequency, then over each clip's valid time frames.
        x = (x * mask).mean(dim=2)
        x = x.sum(dim=-1) / valid_frames[:, None]
        return self.classifier(x)
