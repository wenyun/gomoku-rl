"""The AlphaZero policy/value network: a residual conv tower with two heads."""

from __future__ import annotations

import torch
import torch.nn as nn

from gomoku.encoding import NUM_CHANNELS
from gomoku.nn_common import ConvBlock, ResidualBlock


class PolicyValueNet(nn.Module):
    """Shared trunk; a policy head (move logits) and a value head (scalar).

    The two heads share the trunk so the features learned for "what moves are
    good" also inform "who is winning", which is far more sample-efficient than
    two separate networks.
    """

    def __init__(self, board_size: int = 15, channels: int = 128, blocks: int = 10):
        super().__init__()
        self.board_size = board_size
        n = board_size * board_size

        self.stem = ConvBlock(NUM_CHANNELS, channels)
        self.tower = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])

        # Policy head: 1x1 conv -> 2 planes -> linear to n logits.
        self.policy_conv = ConvBlock(channels, 2, kernel=1)
        self.policy_fc = nn.Linear(2 * n, n)

        # Value head: 1x1 conv -> 1 plane -> MLP -> tanh scalar in [-1, 1].
        self.value_conv = ConvBlock(channels, 1, kernel=1)
        self.value_fc = nn.Sequential(
            nn.Linear(n, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        x = self.tower(x)

        p = self.policy_conv(x).flatten(1)
        policy_logits = self.policy_fc(p)

        v = self.value_conv(x).flatten(1)
        value = self.value_fc(v).squeeze(-1)
        return policy_logits, value
