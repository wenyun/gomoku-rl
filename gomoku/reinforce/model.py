"""Policy network for REINFORCE: board -> distribution over moves."""

from __future__ import annotations

import torch
import torch.nn as nn

from gomoku.encoding import NUM_CHANNELS
from gomoku.nn_common import ConvBlock, ResidualBlock


class PolicyNet(nn.Module):
    """Maps an encoded board to one logit per cell (the move distribution)."""

    def __init__(self, board_size: int = 15, channels: int = 64, blocks: int = 4):
        super().__init__()
        self.board_size = board_size
        self.stem = ConvBlock(NUM_CHANNELS, channels)
        self.tower = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])
        # Policy head: 1x1 conv to 2 planes, then a linear layer to n*n logits.
        self.policy_conv = ConvBlock(channels, 2, kernel=1)
        self.policy_fc = nn.Linear(2 * board_size * board_size, board_size * board_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.tower(x)
        p = self.policy_conv(x)
        p = p.flatten(1)
        return self.policy_fc(p)  # raw logits over all cells
