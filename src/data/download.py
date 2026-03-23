import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import time
import pandas as pd
from datetime import datetime, date, timedelta
from kiteconnect import KiteConnect
from configs import (
    KITE_API_KEY,
    KITE_ACCESS_TOKEN,
    START_DATE,
    END_DATE,
    PRICES_PATH,
    NIFTY50_TICKERS_PATH,
    RAW_DATA_DIR,
)


def get_kite_client() -> KiteConnect:
    kc = KiteConnect(api_key=KITE_API_KEY)
    kc.set_access_token(KITE_ACCESS_TOKEN)
    return kc


def load_nifty50_tickers() -> pd.DataFrame:
    return pd.read_csv(NIFTY50_TICKERS_PATH)


def date_chunks(from_date: str, to_date: str, chunk_days: int = 2000):
    start = datetime.strptime(from_date, "%Y-%m-%d").date()
    end = datetime.strptime(to_date, "%Y-%m-%d").date()
    while start <= end:
        chunk_end = min(start + timedelta(days=chunk_days - 1), end)
        yield start.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")
        start = chunk_end + timedelta(days=1)


def fetch_ohlcv(kc: KiteConnect, instrument_token: int, ticker: str, from_date: str, to_date: str) -> pd.DataFrame:
    chunks = []
    for chunk_from, chunk_to in date_chunks(from_date, to_date):
        data = kc.historical_data(
            instrument_token=instrument_token,
            from_date=chunk_from,
            to_date=chunk_to,
            interval="day",
            continuous=False,
            oi=False,
        )
        chunks.append(pd.DataFrame(data))
        time.sleep(0.3)
    df = pd.concat(chunks, ignore_index=True)
    df["ticker"] = ticker
    return df


def download_prices():
    os.makedirs(RAW_DATA_DIR, exist_ok=True)

    kc = get_kite_client()
    tickers_df = load_nifty50_tickers()

    to_date = END_DATE if END_DATE else date.today().strftime("%Y-%m-%d")

    all_dfs = []
    for _, row in tickers_df.iterrows():
        ticker = row["ticker"]
        token = row["instrument_token"]
        print(f"Downloading {ticker}...")
        try:
            df = fetch_ohlcv(kc, token, ticker, START_DATE, to_date)
            all_dfs.append(df)
        except Exception as e:
            print(f"  Failed for {ticker}: {e}")

    prices = pd.concat(all_dfs, ignore_index=True)
    prices.rename(columns={"date": "Date"}, inplace=True)
    prices["Date"] = pd.to_datetime(prices["Date"]).dt.tz_localize(None)
    prices.set_index(["Date", "ticker"], inplace=True)
    prices.sort_index(inplace=True)

    prices.to_parquet(PRICES_PATH)
    print(f"\nSaved {len(prices)} rows to {PRICES_PATH}")


if __name__ == "__main__":
    download_prices()
