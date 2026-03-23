import torch
import torch.nn as nn
from torch_geometric.nn import GATConv


class StockGAT(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 64, heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.dropout = dropout

        # 3 GAT layers
        # conv1: (N, 19) → (N, hidden*heads) = (N, 256)
        self.conv1 = GATConv(in_channels, hidden, heads=heads, edge_dim=1, dropout=dropout)
        # conv2: (N, 256) → (N, 256)
        self.conv2 = GATConv(hidden * heads, hidden, heads=heads, edge_dim=1, dropout=dropout)
        # conv3: (N, 256) → (N, 64), single head
        self.conv3 = GATConv(hidden * heads, hidden, heads=1, edge_dim=1, dropout=dropout)

        # Return head: predicts expected 21-day return per stock
        self.return_head = nn.Linear(hidden, 1)

        # Risk head: outputs embeddings Z; covariance = Z @ Z.T / hidden (guaranteed PSD)
        self.risk_head = nn.Linear(hidden, hidden)

        self.elu = nn.ELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr):
        # x: (N, in_channels)
        # edge_index: (2, E)
        # edge_attr: (E, 1)

        x = self.elu(self.conv1(x, edge_index, edge_attr))
        x = self.drop(x)

        x = self.elu(self.conv2(x, edge_index, edge_attr))
        x = self.drop(x)

        x = self.elu(self.conv3(x, edge_index, edge_attr))  # (N, hidden)

        mu = self.return_head(x).squeeze(-1)          # (N,) predicted returns
        Z = self.risk_head(x)                          # (N, hidden) risk embeddings
        Z = Z / (Z.norm(dim=1, keepdim=True) + 1e-8)  # normalize rows to unit sphere
        cov = Z @ Z.T / Z.shape[1]                    # (N, N) PSD covariance

        return mu, cov
