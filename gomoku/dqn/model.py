"""Q-network: board -> one Q-value per cell (action)."""

from __future__ import annotations

import torch
import torch.nn as nn

from gomoku.encoding import NUM_CHANNELS
from gomoku.nn_common import ConvBlock, ResidualBlock


class QNet(nn.Module):
    """Estimates Q(s, a) for every cell a on the board."""

    def __init__(self, board_size: int = 15, channels: int = 64, blocks: int = 4):
        super().__init__()
        self.board_size = board_size
        self.stem = ConvBlock(NUM_CHANNELS, channels)
        self.tower = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])
        self.head_conv = ConvBlock(channels, 4, kernel=1)
        self.head_fc = nn.Sequential(
            nn.Linear(4 * board_size * board_size, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, board_size * board_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.tower(x)
        x = self.head_conv(x).flatten(1)
        return self.head_fc(x)  # (B, n*n) Q-values
