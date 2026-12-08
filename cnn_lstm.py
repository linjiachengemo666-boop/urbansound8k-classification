import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence

from cnn import SoundCNN


class SoundCNNLSTM(SoundCNN):
    """Use the CNN's three convolution blocks and classify the last valid LSTM state."""

    def __init__(self, frames_per_step=4):
        super().__init__()
        self.frames_per_step = frames_per_step
        self.lstm = nn.LSTM(input_size=64, hidden_size=64, batch_first=True)

    def forward(self, x, valid_frames):
        time = torch.arange(x.size(-1), device=x.device)
        mask = (time < valid_frames[:, None])[:, None, None, :]
        x = self.block1(x * mask)
        x = self.block2(x * mask)
        x = self.block3(x * mask)

        features = (x * mask).mean(dim=2)  # [batch, channels, time]
        width = self.frames_per_step
        features = F.pad(features, (0, -features.size(-1) % width))
        sums = features.unflatten(-1, (-1, width)).sum(dim=-1)
        starts = torch.arange(sums.size(-1), device=x.device) * width
        counts = (valid_frames[:, None] - starts).clamp(min=1, max=width)
        sequence = (sums / counts[:, None, :]).transpose(1, 2)
        valid_frames = (valid_frames + width - 1) // width
        packed = pack_padded_sequence(sequence, valid_frames.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.classifier(hidden[-1])
