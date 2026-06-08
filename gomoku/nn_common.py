"""Small shared neural-network building blocks (PyTorch).

Kept separate from any single algorithm so the three stages can reuse the same
convolutional "trunk" and you can compare them fairly. Gomoku is a spatial
game, so convolutions (which share weights across the board and respect 2-D
locality) are a natural fit -- much better than flattening the board into a
vector.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Conv -> BatchNorm -> ReLU, the standard vision primitive."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, padding=kernel // 2, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    """A residual block (two convs + skip connection), as in AlphaZero.

    The skip connection lets gradients flow through deep stacks, so we can make
    the network deep enough to spot long-range threats across the board.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


def masked_log_softmax(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """Log-softmax that assigns ~zero probability to illegal moves.

    ``legal_mask`` is a boolean tensor (True = legal). Illegal logits are pushed
    to -inf *before* the softmax so probability mass only lands on legal moves.
    """
    neg_inf = torch.finfo(logits.dtype).min
    masked = torch.where(legal_mask, logits, torch.full_like(logits, neg_inf))
    return F.log_softmax(masked, dim=-1)
