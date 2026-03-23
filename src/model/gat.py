import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class TemporalNodeEncoder(nn.Module):
    """
    Per-node GRU that processes a T-week sequence of node features and
    outputs a hidden state used as the initial node embedding for the GAT.

    By encoding temporal history (momentum persistence, mean-reversion
    dynamics), the GAT receives richer starting representations instead
    of just the current week's snapshot.
    """

    def __init__(self, in_channels: int, hidden: int):
        super().__init__()
        # hidden = in_channels so the GRU output is a drop-in for x,
        # requiring no shape changes in the downstream GAT layers.
        self.gru = nn.GRU(input_size=in_channels, hidden_size=hidden, batch_first=True)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_seq: (N, T, in_channels) — T weekly feature vectors per stock
        Returns:
            (N, hidden) — GRU hidden state encoding the full T-week history
        """
        _, h_n = self.gru(x_seq)  # h_n: (1, N, hidden)
        return h_n.squeeze(0)     # (N, hidden)


class StockGAT(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 64, heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.dropout = dropout

        # 3 GAT layers (edge_dim=2: [magnitude, sign] channels)
        # conv1: (N, in_channels) → (N, hidden*heads)
        self.conv1 = GATConv(in_channels, hidden, heads=heads, edge_dim=2, dropout=dropout)
        # conv2: (N, hidden*heads) → (N, hidden*heads)
        self.conv2 = GATConv(hidden * heads, hidden, heads=heads, edge_dim=2, dropout=dropout)
        # conv3: (N, hidden*heads) → (N, hidden), single head
        self.conv3 = GATConv(hidden * heads, hidden, heads=1, edge_dim=2, dropout=dropout)

        # Residual projections to match dimensions at each layer boundary
        self.res1 = nn.Linear(in_channels, hidden * heads, bias=False)
        self.res2 = nn.Identity()  # same dim: hidden*heads → hidden*heads

        # LayerNorm after each GAT layer for training stability
        self.norm1 = nn.LayerNorm(hidden * heads)
        self.norm2 = nn.LayerNorm(hidden * heads)
        self.norm3 = nn.LayerNorm(hidden)

        # Return head: predicts expected 21-day return per stock
        self.return_head = nn.Linear(hidden, 1)

        # Risk head: outputs embeddings Z; correlation matrix = Z @ Z.T / hidden
        self.risk_head = nn.Linear(hidden, hidden)

        # Volatility head: predicts per-stock annualized volatility (positive via softplus)
        self.sigma_head = nn.Linear(hidden, 1)

        # Temporal encoder: processes T-week node feature sequences before GAT
        # hidden = in_channels so output slots directly into the existing conv1 input
        self.temporal_encoder = TemporalNodeEncoder(in_channels, in_channels)

        self.elu = nn.ELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr, x_seq=None):
        # x:        (N, in_channels)  — current week node features
        # edge_index:(2, E)
        # edge_attr: (E, 1)
        # x_seq:    (N, T, in_channels) optional T-week sequence for temporal encoder

        if x_seq is not None:
            x = self.temporal_encoder(x_seq)  # (N, in_channels)

        # Layer 1 + residual + norm
        h1 = self.elu(self.conv1(x, edge_index, edge_attr))
        h1 = self.norm1(h1 + self.res1(x))
        h1 = self.drop(h1)

        # Layer 2 + residual + norm
        h2 = self.elu(self.conv2(h1, edge_index, edge_attr))
        h2 = self.norm2(h2 + self.res2(h1))
        h2 = self.drop(h2)

        # Layer 3 + norm (no residual: dim changes from hidden*heads → hidden)
        h3 = self.elu(self.conv3(h2, edge_index, edge_attr))
        h3 = self.norm3(h3)                                   # (N, hidden)

        # Predicted returns
        mu = self.return_head(h3).squeeze(-1)                 # (N,)

        # Predicted covariance: D @ corr @ D
        # where corr is a PSD correlation matrix and D = diag(sigma)
        Z = self.risk_head(h3)                                # (N, hidden)
        Z = Z / (Z.norm(dim=1, keepdim=True) + 1e-8)         # unit-norm rows → correlation structure
        corr = Z @ Z.T / Z.shape[1]                          # (N, N) PSD correlation matrix

        sigma = F.softplus(self.sigma_head(h3)).squeeze(-1) + 1e-4  # (N,) positive vol per stock
        cov = sigma.unsqueeze(1) * sigma.unsqueeze(0) * corr  # (N, N) = D @ corr @ D

        return mu, cov
