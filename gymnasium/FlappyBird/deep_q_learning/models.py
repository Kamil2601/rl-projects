import torch
import torch.nn as nn


class DQNv1(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, n_layers: int, n_actions: int):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.n_actions = n_actions


        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            *[
                nn.Sequential(
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.ReLU(),
                )
                for _ in range(self.n_layers - 1)
            ],
            nn.Linear(self.hidden_dim, self.n_actions),
        )


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.to(torch.float32))