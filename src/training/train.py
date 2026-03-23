import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import torch.optim as optim
import numpy as np
import pandas as pd
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.data.graph import build_all_graphs
from src.data.dataset import load_dataset
from src.model.gat import StockGAT
from src.model.portfolio import PortfolioLayer
from src.model.loss import sharpe_loss, ic_loss, cov_aux_loss
from configs import (
    NODE_FEATURES,
    GAT_HIDDEN,
    GAT_HEADS,
    DROPOUT,
    MAX_WEIGHT,
    LEARNING_RATE,
    TRAIN_END,
    VAL_END,
)

CHECKPOINT_PATH = "checkpoints/best_model.pt"
EPOCHS = 150
PATIENCE = 30   # early stopping patience
MIN_SAVE_EPOCH = 10  # don't save checkpoint until model has had time to train


def compute_epoch_metrics(samples, model, portfolio_layer, device):
    """Run through samples without gradient, return mean Sharpe and mean IC."""
    model.eval()
    sharpes = []
    ics = []
    with torch.no_grad():
        for sample in samples:
            # Move tensors individually to avoid PyG Data.to() in-place mutation
            # (which would corrupt the shared graphs[-1] object in the sequence list)
            graph = sample["graph"]
            x = graph.x.to(device)
            edge_index = graph.edge_index.to(device)
            edge_attr = graph.edge_attr.to(device)
            fwd_returns = sample["fwd_returns"].to(device)
            actual_cov = sample["actual_cov"].to(device)
            x_seq = torch.stack([g.x for g in sample["graphs"]], dim=0).permute(1, 0, 2).to(device)

            mu, cov = model(x, edge_index, edge_attr, x_seq=x_seq)
            # IC is always computable (no QP needed)
            ics.append(-ic_loss(mu, fwd_returns).item())
            try:
                w = portfolio_layer(mu, cov)
                loss = sharpe_loss(w, fwd_returns, actual_cov)
                sharpes.append(-loss.item())  # loss is negative Sharpe
            except Exception as e:
                if len(sharpes) == 0:  # print first failure only
                    print(f"    [val error] {type(e).__name__}: {e}")
                pass
    mean_sharpe = float(np.mean(sharpes)) if sharpes else float("-inf")
    mean_ic = float(np.mean(ics)) if ics else 0.0
    return mean_sharpe, mean_ic


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Building graphs...")
    graphs = build_all_graphs()
    dataset = load_dataset(graphs)
    train_samples, val_samples, _ = dataset.split(TRAIN_END, VAL_END)
    n_assets = train_samples[0]["fwd_returns"].shape[0]
    print(f"Train: {len(train_samples)} | Val: {len(val_samples)} | Assets: {n_assets}")

    model = StockGAT(
        in_channels=NODE_FEATURES,
        hidden=GAT_HIDDEN,
        heads=GAT_HEADS,
        dropout=DROPOUT,
    ).to(device)

    portfolio_layer = PortfolioLayer(n_assets=n_assets, max_weight=MAX_WEIGHT)

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)

    os.makedirs("checkpoints", exist_ok=True)
    best_val_sharpe = float("-inf")
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_losses = []

        # Shuffle training samples each epoch
        indices = np.random.permutation(len(train_samples))

        for idx in indices:
            sample = train_samples[idx]
            # Move tensors individually to avoid PyG Data.to() in-place mutation
            # (which would corrupt the shared graphs[-1] object in the sequence list)
            graph = sample["graph"]
            x = graph.x.to(device)
            edge_index = graph.edge_index.to(device)
            edge_attr = graph.edge_attr.to(device)
            fwd_returns = sample["fwd_returns"].to(device)
            actual_cov = sample["actual_cov"].to(device)
            # Stack T weekly node feature tensors → (N, T, F) for GRU temporal encoder
            x_seq = torch.stack([g.x for g in sample["graphs"]], dim=0).permute(1, 0, 2).to(device)

            optimizer.zero_grad()
            mu, cov = model(x, edge_index, edge_attr, x_seq=x_seq)

            try:
                w = portfolio_layer(mu, cov)
                s_loss = sharpe_loss(w, fwd_returns, actual_cov)
                ic_l = ic_loss(mu, fwd_returns)
                cov_l = cov_aux_loss(cov, actual_cov)
                loss = s_loss + 1.0 * ic_l + 0.1 * cov_l
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_losses.append(s_loss.item())
            except Exception as e:
                # QP solver can occasionally fail — skip this sample
                optimizer.zero_grad()
                continue

        scheduler.step()

        # Check for NaN in model weights
        has_nan = any(torch.isnan(p).any() for p in model.parameters())
        if has_nan:
            print(f"  WARNING: NaN detected in model weights at epoch {epoch}")

        train_sharpe = -float(np.mean(epoch_losses)) if epoch_losses else float("-inf")
        val_sharpe, val_ic = compute_epoch_metrics(val_samples, model, portfolio_layer, device)

        print(f"Epoch {epoch:3d} | Train Sharpe: {train_sharpe:.4f} | Val Sharpe: {val_sharpe:.4f} | Val IC: {val_ic:.4f}")

        if val_sharpe > best_val_sharpe and epoch >= MIN_SAVE_EPOCH:
            best_val_sharpe = val_sharpe
            patience_counter = 0
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            print(f"  Saved best model (val Sharpe: {val_sharpe:.4f} | IC: {val_ic:.4f})")
        elif epoch >= MIN_SAVE_EPOCH:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break

    print(f"\nTraining complete. Best val Sharpe: {best_val_sharpe:.4f}")


if __name__ == "__main__":
    train()
