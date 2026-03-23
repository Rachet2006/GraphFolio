import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from configs import RETURNS_PATH, PRICES_PATH, NIFTY50_TICKERS_PATH, CORRELATION_WINDOW


class GraphDataset(Dataset):
    """
    Each item is one weekly snapshot:
      - graphs: list of T PyG Data objects (current + T-1 prior weeks, oldest first)
      - graph:  PyG Data object for current week (same as graphs[-1], kept for compatibility)
      - fwd_returns: (N,) tensor of actual 21-day forward returns
      - actual_cov: (N, N) trailing realized covariance (for loss)
      - week: the rebalance date (for train/val/test splitting)
    """

    def __init__(self, graphs: list, returns: pd.DataFrame, close: pd.DataFrame, tickers: list, seq_len: int = 4):
        """
        Args:
            graphs:  list of (week, Data) tuples from graph.build_all_graphs()
            returns: DataFrame (index=Date, columns=tickers) of 21-day fwd returns
            close:   wide-format daily close prices (index=Date, columns=tickers)
            tickers: ordered list of ticker symbols matching node indices
            seq_len: number of consecutive weeks to include for temporal GRU encoder
        """
        self.seq_len = seq_len
        self.samples = []
        returns.index = pd.to_datetime(returns.index)
        close = close.sort_index()
        daily_returns = close.pct_change(fill_method=None)

        # Build flat list of valid (week, graph) pairs first
        valid_pairs = []
        for week, graph in graphs:
            if week not in returns.index:
                continue
            valid_pairs.append((week, graph))

        for i, (week, graph) in enumerate(valid_pairs):
            fwd = returns.loc[week, tickers].fillna(0.0).values.astype(np.float32)
            fwd_tensor = torch.tensor(fwd, dtype=torch.float)

            # Trailing realized covariance — strictly point-in-time
            window = daily_returns.loc[:week].iloc[-CORRELATION_WINDOW:][tickers]
            window = window.fillna(0.0)
            cov_np = np.cov(window.values.T).astype(np.float32)
            actual_cov = torch.tensor(cov_np, dtype=torch.float)

            # Build T-length sequence of graphs (oldest first), padding with earliest if needed
            start = max(0, i - seq_len + 1)
            seq_graphs = [valid_pairs[j][1] for j in range(start, i + 1)]
            # Pad front if we don't have enough history yet
            while len(seq_graphs) < seq_len:
                seq_graphs.insert(0, seq_graphs[0])
            assert len(seq_graphs) == seq_len

            self.samples.append({
                "week": week,
                "graph": graph,           # current week's graph (backward-compatible)
                "graphs": seq_graphs,     # T-length sequence for temporal encoder
                "fwd_returns": fwd_tensor,
                "actual_cov": actual_cov,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

    def split(self, train_end: str, val_end: str):
        train_end = pd.Timestamp(train_end)
        val_end = pd.Timestamp(val_end)
        train = [s for s in self.samples if s["week"] <= train_end]
        val   = [s for s in self.samples if train_end < s["week"] <= val_end]
        test  = [s for s in self.samples if s["week"] > val_end]
        return train, val, test


def load_dataset(graphs: list) -> GraphDataset:
    returns = pd.read_parquet(RETURNS_PATH)
    tickers_df = pd.read_csv(NIFTY50_TICKERS_PATH)
    tickers = tickers_df["ticker"].tolist()

    prices = pd.read_parquet(PRICES_PATH)
    close = prices["close"].unstack("ticker")
    close.index = pd.to_datetime(close.index)

    return GraphDataset(graphs, returns, close, tickers)
