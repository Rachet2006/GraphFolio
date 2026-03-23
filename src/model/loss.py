import torch
import torch.nn.functional as F


def sharpe_loss(
    weights: torch.Tensor,
    fwd_returns: torch.Tensor,
    actual_cov: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Negative Sharpe ratio loss.

    Args:
        weights:     (N,) portfolio weights, sum to 1
        fwd_returns: (N,) actual forward returns for each stock
        actual_cov:  (N, N) realized covariance matrix
        eps:         small constant for numerical stability

    Returns:
        scalar loss = -(portfolio_return / portfolio_vol)
    """
    weights = weights.float()
    fwd_returns = fwd_returns.float()
    actual_cov = actual_cov.float()

    portfolio_return = (weights * fwd_returns).sum()
    portfolio_var = weights @ actual_cov @ weights
    portfolio_vol = torch.sqrt(portfolio_var + eps)
    return -(portfolio_return / portfolio_vol)


def return_aux_loss(
    mu: torch.Tensor,
    fwd_returns: torch.Tensor,
) -> torch.Tensor:
    """
    Auxiliary MSE loss on predicted returns vs actual forward returns.

    Provides direct supervision to the return head so it learns to predict
    returns accurately, rather than relying solely on sparse gradients
    flowing back through the QP solver.

    Args:
        mu:          (N,) predicted returns from GAT return head
        fwd_returns: (N,) actual forward returns for each stock

    Returns:
        scalar MSE loss
    """
    return F.mse_loss(mu.float(), fwd_returns.float())
