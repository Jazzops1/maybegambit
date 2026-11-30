"""The policy + value network: a small residual network."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from game import NUM_PLANES, POLICY_SIZE


class ResidualBlock(nn.Module):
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


class Network(nn.Module):
    """Input: 18x8x8 board tensor. Output: move logits, value in [-1, 1]."""

    def __init__(self, blocks: int = 4, channels: int = 64):
        super().__init__()
        self.stem = nn.Conv2d(NUM_PLANES, channels, 3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(channels)
        self.blocks = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])

        # Policy head: one logit per move in our 64*73 encoding.
        self.policy_conv = nn.Conv2d(channels, 32, 1, bias=False)
        self.policy_bn = nn.BatchNorm2d(32)
        self.policy_fc = nn.Linear(32 * 8 * 8, POLICY_SIZE)

        # Value head: one number for the side to move.
        self.value_conv = nn.Conv2d(channels, 8, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(8)
        self.value_fc1 = nn.Linear(8 * 8 * 8, 128)
        self.value_fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = F.relu(self.stem_bn(self.stem(x)))
        x = self.blocks(x)

        policy = F.relu(self.policy_bn(self.policy_conv(x)))
        policy = self.policy_fc(torch.flatten(policy, 1))

        value = F.relu(self.value_bn(self.value_conv(x)))
        value = F.relu(self.value_fc1(torch.flatten(value, 1)))
        value = torch.tanh(self.value_fc2(value)).squeeze(1)

        return policy, value


def get_device(name: str = "auto") -> torch.device:
    """Pick the best available device unless one was requested explicitly."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
