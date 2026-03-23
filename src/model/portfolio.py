import torch
import torch.nn as nn


class PortfolioLayer(nn.Module):
    """
    Differentiable Markowitz portfolio optimization layer.

    Solves: maximize  μᵀw - 0.5 * ||Lᵀw||²
            subject to  sum(w) = 1
                        0 <= w <= max_weight

    Where L is the Cholesky factor of the predicted covariance matrix.

    Uses cvxpylayers to make the QP differentiable so gradients flow
    back through the solver into the GAT weights.

    Note: requires cvxpylayers to be installed (needs C++ build tools).
    """

    def __init__(self, n_assets: int = 50, max_weight: float = 0.10):
        super().__init__()
        self.n_assets = n_assets
        self.max_weight = max_weight
        self._layer = None  # built lazily on first forward pass

    def _build_layer(self):
        import cvxpy as cp
        from cvxpylayers.torch import CvxpyLayer

        w = cp.Variable(self.n_assets)
        mu_param = cp.Parameter(self.n_assets)
        L_param = cp.Parameter((self.n_assets, self.n_assets))

        objective = cp.Maximize(mu_param @ w - 0.5 * cp.sum_squares(L_param.T @ w))
        constraints = [
            cp.sum(w) == 1,
            w >= 0,
            w <= self.max_weight,
        ]
        problem = cp.Problem(objective, constraints)
        self._layer = CvxpyLayer(problem, parameters=[mu_param, L_param], variables=[w])

    def forward(self, mu: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mu:  (N,) predicted returns from GAT return head
            cov: (N, N) predicted covariance from GAT risk head

        Returns:
            w: (N,) portfolio weights
        """
        if self._layer is None:
            self._build_layer()

        # Adaptive regularization: scale eps with the mean diagonal value
        eps = cov.diagonal().mean().abs() * 1e-3 + 1e-6
        cov_reg = cov + eps * torch.eye(self.n_assets, device=cov.device)

        # Cholesky in float64 for numerical stability
        L = torch.linalg.cholesky(cov_reg.double()).float()

        # cvxpylayers requires CPU tensors
        (w,) = self._layer(mu.cpu(), L.cpu())
        return w.to(mu.device)
