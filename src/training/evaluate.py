import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from src.data.graph import build_all_graphs
from src.data.dataset import load_dataset
from src.model.gat import StockGAT
from src.model.portfolio import PortfolioLayer
from configs import (
    NODE_FEATURES, GAT_HIDDEN, GAT_HEADS, DROPOUT,
    MAX_WEIGHT, TRAIN_END, VAL_END,
)

CHECKPOINT_PATH = "checkpoints/best_model.pt"
WEEKS_PER_YEAR = 52


def annualized_sharpe(weekly_returns: np.ndarray) -> float:
    mu = weekly_returns.mean()
    sigma = weekly_returns.std()
    return (mu / sigma) * np.sqrt(WEEKS_PER_YEAR) if sigma > 0 else 0.0


def max_drawdown(cumulative_returns: np.ndarray) -> float:
    peak = np.maximum.accumulate(cumulative_returns)
    drawdown = (cumulative_returns - peak) / peak
    return drawdown.min()


def calmar_ratio(weekly_returns: np.ndarray) -> float:
    ann_return = (1 + weekly_returns.mean()) ** WEEKS_PER_YEAR - 1
    mdd = abs(max_drawdown(np.cumprod(1 + weekly_returns)))
    return ann_return / mdd if mdd > 0 else 0.0


def portfolio_turnover(weights_history: list) -> float:
    """Mean absolute weight change per rebalance."""
    turnovers = []
    for i in range(1, len(weights_history)):
        turnovers.append(np.abs(weights_history[i] - weights_history[i - 1]).sum())
    return float(np.mean(turnovers)) if turnovers else 0.0


def run_equal_weight(test_samples) -> np.ndarray:
    n = test_samples[0]["fwd_returns"].shape[0]
    w = np.ones(n) / n
    returns = []
    for s in test_samples:
        fwd = s["fwd_returns"].numpy()
        returns.append((w * fwd).sum())
    return np.array(returns)


def run_markowitz(test_samples, train_samples, ledoit: bool = False) -> np.ndarray:
    """
    Proper walk-forward Markowitz: seeded with training returns, expanding into test.
    Uses only data available BEFORE each test week — no lookahead.
    """
    import cvxpy as cp

    n = test_samples[0]["fwd_returns"].shape[0]

    # Seed history with training returns (all available before test period)
    train_returns = np.stack([s["fwd_returns"].numpy() for s in train_samples])
    test_returns  = np.stack([s["fwd_returns"].numpy() for s in test_samples])

    portfolio_returns = []
    for i, s in enumerate(test_samples):
        # Only use data strictly before test week i
        history = np.vstack([train_returns, test_returns[:i]]) if i > 0 else train_returns
        if history.shape[0] < 5:
            w = np.ones(n) / n
        else:
            if ledoit:
                cov = LedoitWolf().fit(history).covariance_
            else:
                cov = np.cov(history.T)
            mu = history.mean(axis=0)

            w_var = cp.Variable(n)
            obj = cp.Maximize(mu @ w_var - 0.5 * cp.quad_form(w_var, cov))
            constraints = [cp.sum(w_var) == 1, w_var >= 0, w_var <= MAX_WEIGHT]
            prob = cp.Problem(obj, constraints)
            try:
                prob.solve(solver=cp.CLARABEL)
                w = w_var.value if w_var.value is not None else np.ones(n) / n
            except Exception:
                w = np.ones(n) / n

        fwd = s["fwd_returns"].numpy()
        portfolio_returns.append((w * fwd).sum())

    return np.array(portfolio_returns)


def run_gat(test_samples, model, portfolio_layer, device) -> tuple:
    model.eval()
    portfolio_returns = []
    weights_history = []

    with torch.no_grad():
        for s in test_samples:
            # Move tensors individually to avoid PyG Data.to() in-place mutation
            graph = s["graph"]
            x = graph.x.to(device)
            edge_index = graph.edge_index.to(device)
            edge_attr = graph.edge_attr.to(device)
            x_seq = torch.stack([g.x for g in s["graphs"]], dim=0).permute(1, 0, 2).to(device)
            fwd = s["fwd_returns"].numpy()

            mu, cov = model(x, edge_index, edge_attr, x_seq=x_seq)
            try:
                w = portfolio_layer(mu, cov).cpu().numpy()
            except Exception:
                w = np.ones(len(fwd)) / len(fwd)

            weights_history.append(w)
            portfolio_returns.append((w * fwd).sum())

    return np.array(portfolio_returns), weights_history


def print_metrics(name: str, returns: np.ndarray, weights_history: list = None):
    cumret = np.cumprod(1 + returns)
    print(f"\n{'='*40}")
    print(f"  {name}")
    print(f"{'='*40}")
    print(f"  Annualized Sharpe : {annualized_sharpe(returns):.4f}")
    print(f"  Total Return      : {cumret[-1] - 1:.2%}")
    print(f"  Max Drawdown      : {max_drawdown(cumret):.2%}")
    print(f"  Calmar Ratio      : {calmar_ratio(returns):.4f}")
    if weights_history:
        print(f"  Turnover (avg)    : {portfolio_turnover(weights_history):.4f}")


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Building graphs and loading dataset...")
    graphs = build_all_graphs()
    dataset = load_dataset(graphs)
    train_samples, _, test_samples = dataset.split(TRAIN_END, VAL_END)
    n_assets = test_samples[0]["fwd_returns"].shape[0]
    print(f"Test samples: {len(test_samples)} | Assets: {n_assets}")

    # --- Baselines ---
    print("\nRunning baselines...")
    ew_returns = run_equal_weight(test_samples)
    print_metrics("Equal Weight", ew_returns)

    mw_returns = run_markowitz(test_samples, train_samples, ledoit=False)
    print_metrics("Markowitz (Sample Cov)", mw_returns)

    lw_returns = run_markowitz(test_samples, train_samples, ledoit=True)
    print_metrics("Markowitz (Ledoit-Wolf)", lw_returns)

    # --- GAT model ---
    print("\nLoading GAT model...")
    model = StockGAT(in_channels=NODE_FEATURES, hidden=GAT_HIDDEN, heads=GAT_HEADS, dropout=DROPOUT).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    portfolio_layer = PortfolioLayer(n_assets=n_assets, max_weight=MAX_WEIGHT)

    gat_returns, gat_weights = run_gat(test_samples, model, portfolio_layer, device)
    print_metrics("StockGAT", gat_returns, gat_weights)


if __name__ == "__main__":
    evaluate()
