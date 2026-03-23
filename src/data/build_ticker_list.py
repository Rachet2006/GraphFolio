"""
Run this once to generate data/nifty50_tickers.csv with Kite instrument tokens and sectors.
Requires a valid access token in .env.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
from kiteconnect import KiteConnect
from configs import KITE_API_KEY, KITE_ACCESS_TOKEN, NIFTY50_TICKERS_PATH

# Kite tradingsymbol → (lookup_symbol, sector)
# lookup_symbol may differ from tradingsymbol for some stocks
NIFTY50 = {
    "ADANIENT":   ("ADANIENT",   "Industrials"),
    "ADANIPORTS": ("ADANIPORTS", "Industrials"),
    "APOLLOHOSP": ("APOLLOHOSP", "Healthcare"),
    "ASIANPAINT": ("ASIANPAINT", "Consumer Discretionary"),
    "AXISBANK":   ("AXISBANK",   "Financial Services"),
    "BAJAJ-AUTO": ("BAJAJ-AUTO", "Automobile"),
    "BAJFINANCE": ("BAJFINANCE", "Financial Services"),
    "BAJAJFINSV": ("BAJAJFINSV", "Financial Services"),
    "BEL":        ("BEL",        "Industrials"),
    "BHARTIARTL": ("BHARTIARTL", "Telecom"),
    "CIPLA":      ("CIPLA",      "Healthcare"),
    "COALINDIA":  ("COALINDIA",  "Metals & Mining"),
    "DRREDDY":    ("DRREDDY",    "Healthcare"),
    "EICHERMOT":  ("EICHERMOT",  "Automobile"),
    "ETERNAL":    ("ETERNAL",    "Consumer Discretionary"),
    "GRASIM":     ("GRASIM",     "Cement"),
    "HCLTECH":    ("HCLTECH",    "IT"),
    "HDFCBANK":   ("HDFCBANK",   "Financial Services"),
    "HDFCLIFE":   ("HDFCLIFE",   "Financial Services"),
    "HINDALCO":   ("HINDALCO",   "Metals & Mining"),
    "HINDUNILVR": ("HINDUNILVR", "FMCG"),
    "ICICIBANK":  ("ICICIBANK",  "Financial Services"),
    "INDIGO":     ("INDIGO",     "Industrials"),
    "INFY":       ("INFY",       "IT"),
    "ITC":        ("ITC",        "FMCG"),
    "JIOFIN":     ("JIOFIN",     "Financial Services"),
    "JSWSTEEL":   ("JSWSTEEL",   "Metals & Mining"),
    "KOTAKBANK":  ("KOTAKBANK",  "Financial Services"),
    "LT":         ("LT",         "Industrials"),
    "M&M":        ("M&M",        "Automobile"),
    "MARUTI":     ("MARUTI",     "Automobile"),
    "MAXHEALTH":  ("MAXHEALTH",  "Healthcare"),
    "NESTLEIND":  ("NESTLEIND",  "FMCG"),
    "NTPC":       ("NTPC",       "Power"),
    "ONGC":       ("ONGC",       "Oil & Gas"),
    "POWERGRID":  ("POWERGRID",  "Power"),
    "RELIANCE":   ("RELIANCE",   "Oil & Gas"),
    "SBILIFE":    ("SBILIFE",    "Financial Services"),
    "SBIN":       ("SBIN",       "Financial Services"),
    "SHRIRAMFIN": ("SHRIRAMFIN", "Financial Services"),
    "SUNPHARMA":  ("SUNPHARMA",  "Healthcare"),
    "TATAMOTORS": ("TATAMOTORS", "Automobile"),
    "TATACONSUM": ("TATACONSUM", "FMCG"),
    "TATASTEEL":  ("TATASTEEL",  "Metals & Mining"),
    "TCS":        ("TCS",        "IT"),
    "TECHM":      ("TECHM",      "IT"),
    "TITAN":      ("TITAN",      "Consumer Discretionary"),
    "TRENT":      ("TRENT",      "Consumer Discretionary"),
    "ULTRACEMCO": ("ULTRACEMCO", "Cement"),
    "WIPRO":      ("WIPRO",      "IT"),
}


def build_ticker_list():
    kc = KiteConnect(api_key=KITE_API_KEY)
    kc.set_access_token(KITE_ACCESS_TOKEN)

    instruments = kc.instruments("NSE")
    instruments_df = pd.DataFrame(instruments)

    all_symbols = [lookup for lookup, _ in NIFTY50.values()]

    nse_stocks = instruments_df[
        (instruments_df["tradingsymbol"].isin(all_symbols)) &
        (instruments_df["instrument_type"] == "EQ")
    ][["tradingsymbol", "instrument_token", "name"]].copy()

    nse_stocks.rename(columns={"tradingsymbol": "ticker"}, inplace=True)

    # Add sector
    sector_map = {lookup: sector for _, (lookup, sector) in NIFTY50.items()}
    nse_stocks["sector"] = nse_stocks["ticker"].map(sector_map)

    nse_stocks.reset_index(drop=True, inplace=True)

    missing = set(all_symbols) - set(nse_stocks["ticker"])
    if missing:
        print(f"Warning: could not find tokens for: {missing}")

    nse_stocks.to_csv(NIFTY50_TICKERS_PATH, index=False)
    print(f"Saved {len(nse_stocks)} tickers to {NIFTY50_TICKERS_PATH}")
    print(nse_stocks.to_string(index=False))


if __name__ == "__main__":
    build_ticker_list()
