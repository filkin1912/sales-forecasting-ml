import torch
from torch import nn


class SalesNN(nn.Module):
    def __init__(self, num_features=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_features, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )

    def forward(self, x):
        return self.net(x)
