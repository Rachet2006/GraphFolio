import torch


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
