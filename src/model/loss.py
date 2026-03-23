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


def ic_loss(
    mu: torch.Tensor,
    fwd_returns: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Information Coefficient (IC) loss: negative Pearson correlation between
    predicted scores and actual forward returns (cross-sectional).

    Scale-invariant: naturally handles z-scored features predicting absolute
    returns by focusing purely on relative ranking, not magnitude. A model
    maximizing IC learns to rank stocks correctly for cross-sectional selection.

    Args:
        mu:          (N,) predicted return scores from GAT return head
        fwd_returns: (N,) actual forward returns for each stock
        eps:         small constant for numerical stability

    Returns:
        scalar in [-1, 1], lower = better (we minimize -IC)
    """
    mu_f = mu.float()
    r_f = fwd_returns.float()
    mu_z = mu_f - mu_f.mean()
    r_z = r_f - r_f.mean()
    corr = (mu_z * r_z).sum() / (mu_z.norm() * r_z.norm() + eps)
    return -corr


def cov_aux_loss(
    pred_cov: torch.Tensor,
    actual_cov: torch.Tensor,
) -> torch.Tensor:
    """
    Normalized MSE between predicted and realized covariance matrices.

    Directly supervises the covariance head instead of relying solely on
    sparse gradients flowing back through the QP solver. Both matrices are
    normalized to unit diagonal scale before MSE to handle magnitude mismatch
    between the learned and realized covariance scales.

    Args:
        pred_cov:   (N, N) predicted covariance from GAT risk head
        actual_cov: (N, N) realized covariance from rolling window

    Returns:
        scalar MSE loss on normalized covariances
    """
    pred_scale = pred_cov.diagonal().mean().abs().clamp(min=1e-8)
    actual_scale = actual_cov.float().diagonal().mean().abs().clamp(min=1e-8)
    return F.mse_loss(pred_cov.float() / pred_scale, actual_cov.float() / actual_scale)
