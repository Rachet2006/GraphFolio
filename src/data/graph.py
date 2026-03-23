import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from configs import (
    PRICES_PATH,
    FEATURES_PATH,
    NIFTY50_TICKERS_PATH,
    SECTOR_EDGES_PATH,
    CORRELATION_THRESHOLD,
    CORRELATION_WINDOW,
    REBALANCE_FREQ,
)


def build_ticker_index(tickers_df: pd.DataFrame) -> dict:
    """Maps ticker symbol → integer node index (0–49)"""
    return {ticker: i for i, ticker in enumerate(tickers_df["ticker"].tolist())}


def build_static_edges(sector_edges_path: str, ticker_index: dict):
    """
    Load hand-curated sector/supply-chain edges.
    Returns edge_index (2, E) and edge_attr (E, 2) as tensors.
    Channel 0: edge weight magnitude. Channel 1: sign (always +1 for sector edges).
    """
    df = pd.read_csv(sector_edges_path)

    # Drop edges where either node isn't in our universe
    df = df[df["source"].isin(ticker_index) & df["target"].isin(ticker_index)]

    src = [ticker_index[s] for s in df["source"]]
    dst = [ticker_index[t] for t in df["target"]]
    weights = df["weight"].tolist()

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    magnitudes = torch.tensor([abs(w) for w in weights], dtype=torch.float)
    signs = torch.ones(len(weights), dtype=torch.float)  # sector edges are always positive
    edge_attr = torch.stack([magnitudes, signs], dim=1)   # (E, 2)
    return edge_index, edge_attr


def build_correlation_edges(close_window: pd.DataFrame, ticker_index: dict, threshold: float):
    """
    Build dynamic correlation edges from a (days, tickers) window of close prices.
    Only keeps edges where |correlation| > threshold.
    Returns edge_index (2, E) and edge_attr (E, 2): [magnitude, sign] per edge.
    Separating magnitude from sign lets GAT attend differently to positive vs
    negative correlations (e.g. pairs trading vs momentum following).
    """
    returns = close_window.pct_change(fill_method=None).dropna(how="all")
    corr = returns.corr()

    src, dst, weights = [], [], []
    tickers = list(ticker_index.keys())

    for i, t1 in enumerate(tickers):
        for j, t2 in enumerate(tickers):
            if i == j:
                continue
            if t1 not in corr.columns or t2 not in corr.columns:
                continue
            val = corr.loc[t1, t2]
            if pd.isna(val):
                continue
            if abs(val) > threshold:
                src.append(ticker_index[t1])
                dst.append(ticker_index[t2])
                weights.append(float(val))

    if len(src) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 2), dtype=torch.float)
    else:
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        magnitudes = torch.tensor([abs(w) for w in weights], dtype=torch.float)
        signs = torch.tensor([1.0 if w >= 0 else -1.0 for w in weights], dtype=torch.float)
        edge_attr = torch.stack([magnitudes, signs], dim=1)  # (E, 2)

    return edge_index, edge_attr


def build_graph_for_week(
    week: pd.Timestamp,
    features: pd.DataFrame,
    close: pd.DataFrame,
    ticker_index: dict,
    static_edge_index: torch.Tensor,
    static_edge_attr: torch.Tensor,
) -> Data:
    """
    Builds a single PyG Data object for one rebalance week.
    """
    tickers = list(ticker_index.keys())

    # Node features: (50, num_features)
    week_features = features.xs(week, level="Date").reindex(tickers).fillna(0.0)
    x = torch.tensor(week_features.values, dtype=torch.float)

    # Dynamic correlation edges from trailing 63-day window
    close_window = close.loc[:week].iloc[-CORRELATION_WINDOW:]
    corr_edge_index, corr_edge_attr = build_correlation_edges(
        close_window, ticker_index, CORRELATION_THRESHOLD
    )

    # Combine static + dynamic edges
    edge_index = torch.cat([static_edge_index, corr_edge_index], dim=1)
    edge_attr = torch.cat([static_edge_attr, corr_edge_attr], dim=0)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


GRAPH_CACHE_PATH = "data/processed/graphs.pt"


def build_all_graphs(force_rebuild: bool = False) -> list:
    """
    Builds one PyG Data object per rebalance week.
    Caches to disk so subsequent runs load instantly.
    """
    if not force_rebuild and os.path.exists(GRAPH_CACHE_PATH):
        print("Loading graphs from cache...")
        graphs = torch.load(GRAPH_CACHE_PATH, weights_only=False)
        print(f"Loaded {len(graphs)} graphs. Sample: {graphs[0][1]}")
        return graphs

    tickers_df = pd.read_csv(NIFTY50_TICKERS_PATH)
    ticker_index = build_ticker_index(tickers_df)

    features = pd.read_parquet(FEATURES_PATH)
    features.index = features.index.set_levels(
        pd.to_datetime(features.index.get_level_values("Date").unique()), level="Date"
    )

    prices = pd.read_parquet(PRICES_PATH)
    close = prices["close"].unstack("ticker")
    close.index = pd.to_datetime(close.index)
    close = close.sort_index()

    static_edge_index, static_edge_attr = build_static_edges(SECTOR_EDGES_PATH, ticker_index)

    weeks = features.index.get_level_values("Date").unique().sort_values()

    graphs = []
    for i, week in enumerate(weeks):
        graph = build_graph_for_week(
            week, features, close, ticker_index,
            static_edge_index, static_edge_attr
        )
        graphs.append((week, graph))
        if (i + 1) % 50 == 0:
            print(f"  Built {i + 1}/{len(weeks)} graphs...")

    torch.save(graphs, GRAPH_CACHE_PATH)
    print(f"Built {len(graphs)} graphs. Sample: {graphs[0][1]}")
    return graphs


if __name__ == "__main__":
    graphs = build_all_graphs()
