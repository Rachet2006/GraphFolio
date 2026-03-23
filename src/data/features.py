import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd
from configs import (
    PRICES_PATH,
    FEATURES_PATH,
    RETURNS_PATH,
    NIFTY50_TICKERS_PATH,
    PROCESSED_DATA_DIR,
    CORRELATION_WINDOW,
    REBALANCE_FREQ,
    FORWARD_RETURN_DAYS,
)

# Approx trading days for momentum windows
MOMENTUM_WINDOWS = {"1m": 21, "3m": 63, "12m": 252}


def load_prices() -> pd.DataFrame:
    """Returns wide-format close prices: index=Date, columns=ticker"""
    prices = pd.read_parquet(PRICES_PATH)
    close = prices["close"].unstack("ticker")
    close.index = pd.to_datetime(close.index)
    close = close.sort_index()
    return close


def compute_weekly_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Resample daily close to weekly (Friday) returns"""
    weekly_close = close.resample(REBALANCE_FREQ).last()
    weekly_returns = weekly_close.pct_change()
    return weekly_returns


def compute_momentum(close: pd.DataFrame, weeks: pd.DatetimeIndex) -> pd.DataFrame:
    """
    For each rebalance week, compute trailing momentum returns.
    Strictly point-in-time: uses only data up to and including that week's Friday.
    """
    records = []
    for week in weeks:
        row = {"Date": week}
        for label, days in MOMENTUM_WINDOWS.items():
            past = close.loc[:week].iloc[-days - 1:-1]  # exclude current week
            if len(past) < days // 2:
                for ticker in close.columns:
                    row[f"mom_{label}_{ticker}"] = np.nan
            else:
                ret = (past.iloc[-1] / past.iloc[0]) - 1
                for ticker, val in ret.items():
                    row[f"mom_{label}_{ticker}"] = val
        records.append(row)
    return pd.DataFrame(records).set_index("Date")


def compute_beta(close: pd.DataFrame, weeks: pd.DatetimeIndex, nifty_ticker: str = "NIFTY50") -> pd.DataFrame:
    """
    Rolling 63-day beta of each stock vs equal-weight index proxy.
    Uses daily returns up to each rebalance week — point-in-time.
    """
    daily_returns = close.pct_change(fill_method=None).dropna(how="all")
    market_return = daily_returns.mean(axis=1)  # equal-weight proxy for NIFTY 50

    records = []
    for week in weeks:
        window = daily_returns.loc[:week].iloc[-CORRELATION_WINDOW:]
        mkt_window = market_return.loc[:week].iloc[-CORRELATION_WINDOW:]
        row = {"Date": week}
        if len(window) < CORRELATION_WINDOW // 2:
            for ticker in close.columns:
                row[f"beta_{ticker}"] = np.nan
        else:
            mkt_var = mkt_window.var()
            for ticker in close.columns:
                if mkt_var == 0:
                    row[f"beta_{ticker}"] = np.nan
                else:
                    cov = window[ticker].cov(mkt_window)
                    row[f"beta_{ticker}"] = cov / mkt_var
        records.append(row)
    return pd.DataFrame(records).set_index("Date")


def compute_log_volume(prices: pd.DataFrame, weeks: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Log average daily volume over trailing 21 trading days.
    """
    volume = prices["volume"].unstack("ticker")
    volume.index = pd.to_datetime(volume.index)

    records = []
    for week in weeks:
        window = volume.loc[:week].iloc[-21:]
        row = {"Date": week}
        avg_vol = window.mean()
        for ticker, val in avg_vol.items():
            row[f"logvol_{ticker}"] = np.log1p(val)
        records.append(row)
    return pd.DataFrame(records).set_index("Date")


def compute_sector_onehot(tickers_df: pd.DataFrame, tickers: list) -> pd.DataFrame:
    """Static sector one-hot — same for every week"""
    sector_map = tickers_df.set_index("ticker")["sector"]
    sectors = sorted(sector_map.unique())
    rows = {}
    for ticker in tickers:
        sector = sector_map.get(ticker, "Unknown")
        rows[ticker] = {f"sector_{s}": int(s == sector) for s in sectors}
    return pd.DataFrame(rows).T  # index=ticker


def compute_forward_returns(close: pd.DataFrame, weeks: pd.DatetimeIndex) -> pd.DataFrame:
    """
    21-day forward return for each stock from each rebalance week.
    Used as training labels — NOT included in node features.
    """
    daily_returns = close.pct_change(fill_method=None)
    records = []
    for week in weeks:
        future = daily_returns.loc[week:].iloc[1: FORWARD_RETURN_DAYS + 1]
        if len(future) < FORWARD_RETURN_DAYS // 2:
            continue
        fwd = (1 + future).prod() - 1
        row = {"Date": week}
        for ticker, val in fwd.items():
            row[ticker] = val
        records.append(row)
    return pd.DataFrame(records).set_index("Date")


def build_features():
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    prices_raw = pd.read_parquet(PRICES_PATH)
    close = prices_raw["close"].unstack("ticker")
    close.index = pd.to_datetime(close.index)
    close = close.sort_index()

    tickers_df = pd.read_csv(NIFTY50_TICKERS_PATH)
    tickers = list(close.columns)

    # Weekly rebalance dates
    weekly_close = close.resample(REBALANCE_FREQ).last()
    weeks = weekly_close.index

    print("Computing momentum...")
    mom = compute_momentum(close, weeks)

    print("Computing beta...")
    beta = compute_beta(close, weeks)

    print("Computing log volume...")
    logvol = compute_log_volume(prices_raw, weeks)

    print("Computing sector one-hot...")
    sector_oh = compute_sector_onehot(tickers_df, tickers)

    records = []
    for ticker in tickers:
        df_ticker = pd.DataFrame(index=weeks)
        df_ticker.index.name = "Date"

        # Momentum
        for label in MOMENTUM_WINDOWS:
            col = f"mom_{label}_{ticker}"
            df_ticker[f"mom_{label}"] = mom[col] if col in mom.columns else np.nan

        # Beta
        beta_col = f"beta_{ticker}"
        df_ticker["beta"] = beta[beta_col] if beta_col in beta.columns else np.nan

        # Log volume
        logvol_col = f"logvol_{ticker}"
        df_ticker["logvol"] = logvol[logvol_col] if logvol_col in logvol.columns else np.nan

        # Sector one-hot (static per ticker)
        if ticker in sector_oh.index:
            for scol in sector_oh.columns:
                df_ticker[scol] = sector_oh.loc[ticker, scol]

        df_ticker["ticker"] = ticker
        records.append(df_ticker)

    features = pd.concat(records).reset_index().set_index(["Date", "ticker"])
    features = features.sort_index()

    features.to_parquet(FEATURES_PATH)
    print(f"Saved features: {features.shape} → {FEATURES_PATH}")

    print("Computing forward returns...")
    fwd = compute_forward_returns(close, weeks)
    fwd.to_parquet(RETURNS_PATH)
    print(f"Saved forward returns: {fwd.shape} → {RETURNS_PATH}")


if __name__ == "__main__":
    build_features()
