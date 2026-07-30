import torch
import torch.nn as nn


class SimpleClassifier(nn.Module):

    def __init__(self):
        super(SimpleClassifier, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 2)
        )

    def forward(self, x):
        return self.network(x)