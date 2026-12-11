"""Sub-network architectures for approximating sigma^T(t_n, x) * grad u(t_n, x).

Reference: Han, Jentzen, and E (2018), Section "Neural Network Architecture"
and Section "Implementation" (pp. 9-11, Fig. 4).
"""

import torch
from torch import nn


class SubNetwork(nn.Module):
    """Feedforward sub-network at time step t_n (Eq. 7).

    Paper specification (p. 11):
        - 4 layers: d -> (d + 10) -> (d + 10) -> d
        - Batch normalization right after each linear transformation and before ReLU.

    Note: Preserved from your initial `tools/model.py`; BatchNorm layers still
    need to be added to match the paper.
    """

    def __init__(self, input_size: int, hidden_size: int, output_size: int) -> None:
        super().__init__()
        self.bn_in = nn.BatchNorm1d(input_size)
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.bn2 = nn.BatchNorm1d(hidden_size)
        self.output = nn.Linear(hidden_size, output_size)
        self.bn3 = nn.BatchNorm1d(output_size)
        # TODO: Add BatchNorm1d layers right after linear layers (paper p. 11).

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bn_in(x)
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.output(x)
        x = self.bn3(x)
        return x


class ResidualSubNetwork(nn.Module):
    """Residual sub-network with skip connections for the Table 1 ablation (p. 11).

    Paper specification (p. 11, Table 1):
        - H hidden layers (H in {0, 1, 2, 3, 4}), each of width d.
        - Residual structure with skip connection.
        - Total parameterized layers across N time steps: (H + 1)(N - 1).
    """

    def __init__(self, dim: int, num_hidden_layers: int) -> None:
        super().__init__()
        self.dim = dim
        self.num_hidden_layers = num_hidden_layers
        raise NotImplementedError("TODO: Implement ResidualSubNetwork for Table 1 (p. 11).")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
