import torch
import torch.nn as nn

class SimpleNet(nn.Module):
    def __init__(self, in_features: int, hidden_size: int, out_features: int):
        super().__init__()
        self.lin1 = nn.Linear(in_features, hidden_size)
        self.act = nn.ReLU()
        self.lin2 = nn.Linear(hidden_size, out_features)
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns a float32 tensor of shape (batch, out_features).
        """
        h1 = self.lin1(x)
        h2 = self.act(h1)
        return self.lin2(h2)
        
