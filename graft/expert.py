"""Expert networks.  They are ordinary nn.Modules with no bridge-specific code:
the bridge attaches to them from outside through forward hooks (see bridge.py).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return F.relu(x + self.c2(F.relu(self.c1(x))))


class SpatialAttention(nn.Module):
    """One pre-LN self-attention block over the spatial positions of a conv map."""

    def __init__(self, c, n_pos, heads=4):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, n_pos, c))
        nn.init.normal_(self.pos, std=0.02)
        self.ln1 = nn.LayerNorm(c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(c)
        self.mlp = nn.Sequential(nn.Linear(c, 2 * c), nn.ReLU(), nn.Linear(2 * c, c))

    def forward(self, x):  # x: B,C,H,W
        B, C, H, W = x.shape
        t = x.flatten(2).transpose(1, 2) + self.pos
        q = self.ln1(t)
        t = t + self.attn(q, q, q, need_weights=False)[0]
        t = t + self.mlp(self.ln2(t))
        return t.transpose(1, 2).reshape(B, C, H, W)


class PlayedDistribution(nn.Module):
    """Parameter-free tap: the distribution the policy actually plays from, i.e. the softmax
    of its logits over legal columns (a column is illegal when all its cells are occupied)."""

    def forward(self, logits, planes):
        full = planes.sum(1).sum(1) >= planes.shape[2]          # (B, W)
        return torch.softmax(logits.masked_fill(full, -1e9), -1)


class C4Policy(nn.Module):
    """CNN with an attention block.  Policy only: board planes -> column logits.
    It has no value head and never sees language."""

    def __init__(self, c=64, h=4, w=5, n_actions=5):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(2, c, 3, padding=1), nn.ReLU())
        self.block1 = ResBlock(c)
        self.block2 = ResBlock(c)
        self.block3 = ResBlock(c)
        self.attn = SpatialAttention(c, h * w)
        self.fc1 = nn.Sequential(nn.Flatten(), nn.Linear(c * h * w, 256), nn.ReLU())
        self.out = nn.Linear(256, n_actions)
        self.policy = PlayedDistribution()

    def forward(self, x):
        planes = x
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.attn(x)
        x = self.fc1(x)
        y = self.out(x)
        self.policy(y, planes)      # exposed as a read tap; the returned output stays the raw logits
        return y


class SmallCNN(nn.Module):
    """Plain image classifier (no attention) used as a second, different expert."""

    def __init__(self, n_classes=10, c=48, in_ch=3):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(in_ch, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d(2))
        self.conv2 = nn.Sequential(nn.Conv2d(c, 2 * c, 3, padding=1), nn.BatchNorm2d(2 * c), nn.ReLU(), nn.MaxPool2d(2))
        self.conv3 = nn.Sequential(nn.Conv2d(2 * c, 4 * c, 3, padding=1), nn.BatchNorm2d(4 * c), nn.ReLU(), nn.MaxPool2d(2))
        self.conv4 = nn.Sequential(nn.Conv2d(4 * c, 4 * c, 3, padding=1), nn.BatchNorm2d(4 * c), nn.ReLU(), nn.MaxPool2d(2))
        self.fc1 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * c, 256), nn.ReLU())
        self.out = nn.Linear(256, n_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.fc1(x)
        return self.out(x)
